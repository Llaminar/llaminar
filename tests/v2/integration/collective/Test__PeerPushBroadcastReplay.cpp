/**
 * @file Test__PeerPushBroadcastReplay.cpp
 * @brief CUDA and ROCm captured-graph replay proof for direct PeerPushBroadcast
 *        (FP32/INT32 single-buffer up to f15 640 KB and packed 1..7-field metadata).
 *
 * Exercises production LocalTPContext::broadcastRawOnStream,
 * LocalTPContext::collectiveSidebandSpanOnStream, and interleaved
 * LocalTPContext::allreduceOnStream inside one retained captured GPU graph
 * replayed twelve times with fresh recorded inputs and per-participant poison.
 * Verifies exact bit-for-bit equality (memcmp == 0, including signaling NaNs,
 * negative zero, and subnormals), untouched guard stripes, rotating roots,
 * LL64/Bulk128/Mode-1 inbox and epoch interoperability, and legal same-pointer
 * Condition field aliasing.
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
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/MPIContext.h"

using namespace llaminar2;

namespace
{
    void require(bool ok, const char *message)
    {
        if (!ok)
            throw std::runtime_error(message);
    }

    /** @brief Deterministic raw 32-bit pattern covering sNaN, qNaN, -0.0f, subnormals, and replay-varying bits. */
    std::uint32_t recordedRawWord(int replay, std::size_t slot, std::size_t idx) noexcept
    {
        if (idx < 8u)
        {
            static constexpr std::array<std::uint32_t, 8> kSpecialBits{
                0x7f800001u, // signaling NaN
                0x7fc12345u, // quiet NaN
                0x80000000u, // -0.0f / INT32_MIN
                0x00000001u, // smallest positive subnormal
                0x7f7fffffu, // FLT_MAX
                0xff800000u, // -Inf
                0xffffffffu, // all ones / -1
                0x00000000u, // +0.0f
            };
            const std::uint32_t base = kSpecialBits[(idx + static_cast<std::size_t>(replay)) % kSpecialBits.size()];
            return (idx == 0u) ? (0x7f800001u | ((static_cast<std::uint32_t>(replay) & 0x3fu) << 8)) : base;
        }
        const std::uint32_t x = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(replay) * 0x9e3779b9u) ^
            (static_cast<std::uint64_t>(slot + 1u) * 0x85ebca6bu) ^
            (static_cast<std::uint64_t>(idx + 1u) * 0xc2b2ae35u));
        return x ^ (x >> 16);
    }

    std::uint32_t poisonWord(int replay, int participant, std::size_t idx) noexcept
    {
        return 0xdead0000u ^ (static_cast<std::uint32_t>(replay) << 12) ^
            (static_cast<std::uint32_t>(participant + 1) << 8) ^
            static_cast<std::uint32_t>(idx & 0xffu);
    }

    struct BroadcastSlice
    {
        std::size_t offset_words;
        std::size_t words;
        int root;
        const char *label;
    };

    void runPeerPushBroadcastCapturedReplay(DeviceId first, int degree)
    {
        auto *backend = getBackendFor(first);
        ASSERT_NE(backend, nullptr);
        if (backend->deviceCount() < degree)
            GTEST_SKIP() << "Requires " << degree << " native GPUs";

        // Publish canonical hardware discovery so RCCL/NCCL coordinators observe the real P2P clique.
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

        // Production PP activation geometry maxes at 16 * 10,240 = 163,840 FP32 words (<= 262,144 PeerPush bank).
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
        ::testing::Test::RecordProperty(
            "peer_push_active", tp->hasRankOrderedPeerPush() ? "true" : "false");

        // Build disjoint FP32 broadcast slices separated by 16-word guard stripes.
        constexpr std::size_t kGuard = 16u;
        const std::array<std::pair<std::size_t, const char *>, 9> kFP32Cases{{
            {1u, "bcast_fp32_1"},
            {33u, "bcast_fp32_33"},
            {513u, "bcast_fp32_513"},
            {8191u, "bcast_fp32_8191_ll64_edge"},
            {8192u, "bcast_fp32_8192_bulk128_edge"},
            {8193u, "bcast_fp32_8193_bulk128_tail"},
            {10240u, "bcast_fp32_m1_40kb"},
            {81920u, "bcast_fp32_f7_320kb"},
            {163840u, "bcast_fp32_f15_640kb"},
        }};
        std::vector<BroadcastSlice> fp32_slices;
        fp32_slices.reserve(kFP32Cases.size());
        std::size_t fp32_total_words = kGuard;
        for (std::size_t idx = 0; idx < kFP32Cases.size(); ++idx)
        {
            // Keep 4-byte (non-16B) alignment on odd cases to exercise unaligned vector tails as well.
            const std::size_t offset = fp32_total_words + (idx % 2u == 1u ? 1u : 0u);
            fp32_slices.push_back({offset, kFP32Cases[idx].first, static_cast<int>(idx) % degree, kFP32Cases[idx].second});
            fp32_total_words = ((offset + kFP32Cases[idx].first + kGuard + 15u) / 16u) * 16u;
        }

        // Packed INT32 metadata + single-buffer INT32 arena (every field surrounded by guard words).
        constexpr std::size_t kInt32SingleOffset = 8u;
        constexpr std::size_t kInt32SingleWords = 33u;
        // Condition: 3 fields (pos, len [aliases pos!], stop)
        constexpr std::size_t kCondPosOffset = 64u;
        constexpr std::size_t kCondStopOffset = 80u;
        // Verifier M=16: 3 fields (count=1, draft_tokens=16, positions=16)
        constexpr std::size_t kVerCountOffset = 96u;
        constexpr std::size_t kVerTokensOffset = 112u;
        constexpr std::size_t kVerPosOffset = 144u;
        // CommittedState: 4 scalar fields
        constexpr std::array<std::size_t, 4> kCommitOffsets{192u, 208u, 224u, 240u};
        // CommittedStateWithMoERounds: 7 scalar fields (non-contiguous!)
        constexpr std::array<std::size_t, 7> kMoECommitOffsets{272u, 288u, 304u, 320u, 336u, 352u, 368u};
        constexpr std::size_t kInt32ArenaWords = 400u;

        // Interleaved allreduce buffers (LL64 2560 + Bulk128 10240).
        constexpr std::size_t kAllreduceSmallWords = 2560u;
        constexpr std::size_t kAllreduceLargeWords = 10240u;

        constexpr int kReplays = 12;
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
                        void *const stream = gpu.getOrCreateAuxiliaryStream("peer_push_broadcast_replay");
                        FP32Tensor fp32_buf({fp32_total_words}, device);
                        FP32Tensor ar_small({kAllreduceSmallWords}, device);
                        FP32Tensor ar_large({kAllreduceLargeWords}, device);
                        INT32Tensor int32_arena({kInt32ArenaWords}, std::vector<std::int32_t>(kInt32ArenaWords, 0));

                        std::memset(fp32_buf.mutable_data(), 0, fp32_total_words * sizeof(float));
                        std::memset(ar_small.mutable_data(), 0, kAllreduceSmallWords * sizeof(float));
                        std::memset(ar_large.mutable_data(), 0, kAllreduceLargeWords * sizeof(float));
                        for (auto *t : std::array<TensorBase *, 4>{&fp32_buf, &ar_small, &ar_large, &int32_arena})
                            require(t->ensureOnDevice(device, stream), "device tensor upload failed");
                        require(gpu.synchronizeStreamChecked(stream), "initial upload sync failed");

                        auto *fp32_dev = static_cast<float *>(fp32_buf.gpu_data_ptr());
                        auto *int32_dev = static_cast<std::int32_t *>(int32_arena.gpu_data_ptr());

                        // Build the 4 packed sideband schemas (Condition with legal pos==len alias,
                        // Verifier M=16, CommittedState 4-field, CommittedStateWithMoERounds 7-field).
                        const int cond_root = 0;
                        const int ver_root = 1 % degree;
                        const int commit_root = 0;
                        const int moe_root = degree - 1;

                        const std::array<LocalTPCollectiveSidebandBuffer, 3> cond_fields{{
                            {.kind = LocalTPCollectiveSidebandKind::Broadcast,
                             .send_buffer = int32_dev + kCondPosOffset, .recv_buffer = int32_dev + kCondPosOffset,
                             .element_count = 1u, .dtype = CollectiveDataType::INT32,
                             .root_device_index = cond_root, .name = "cond_pos"},
                            {.kind = LocalTPCollectiveSidebandKind::Broadcast,
                             .send_buffer = int32_dev + kCondPosOffset, .recv_buffer = int32_dev + kCondPosOffset,
                             .element_count = 1u, .dtype = CollectiveDataType::INT32,
                             .root_device_index = cond_root, .name = "cond_len_alias"},
                            {.kind = LocalTPCollectiveSidebandKind::Broadcast,
                             .send_buffer = int32_dev + kCondStopOffset, .recv_buffer = int32_dev + kCondStopOffset,
                             .element_count = 1u, .dtype = CollectiveDataType::INT32,
                             .root_device_index = cond_root, .name = "cond_stop"},
                        }};
                        const std::array<LocalTPCollectiveSidebandBuffer, 3> ver_fields{{
                            {.kind = LocalTPCollectiveSidebandKind::Broadcast,
                             .send_buffer = int32_dev + kVerCountOffset, .recv_buffer = int32_dev + kVerCountOffset,
                             .element_count = 1u, .dtype = CollectiveDataType::INT32,
                             .root_device_index = ver_root, .name = "ver_count"},
                            {.kind = LocalTPCollectiveSidebandKind::Broadcast,
                             .send_buffer = int32_dev + kVerTokensOffset, .recv_buffer = int32_dev + kVerTokensOffset,
                             .element_count = 16u, .dtype = CollectiveDataType::INT32,
                             .root_device_index = ver_root, .name = "ver_tokens"},
                            {.kind = LocalTPCollectiveSidebandKind::Broadcast,
                             .send_buffer = int32_dev + kVerPosOffset, .recv_buffer = int32_dev + kVerPosOffset,
                             .element_count = 16u, .dtype = CollectiveDataType::INT32,
                             .root_device_index = ver_root, .name = "ver_pos"},
                        }};
                        std::array<LocalTPCollectiveSidebandBuffer, 4> commit_fields{};
                        for (std::size_t f = 0; f < commit_fields.size(); ++f)
                        {
                            commit_fields[f] = {
                                .kind = LocalTPCollectiveSidebandKind::Broadcast,
                                .send_buffer = int32_dev + kCommitOffsets[f],
                                .recv_buffer = int32_dev + kCommitOffsets[f],
                                .element_count = 1u,
                                .dtype = CollectiveDataType::INT32,
                                .root_device_index = commit_root,
                                .name = "commit_" + std::to_string(f),
                            };
                        }
                        std::array<LocalTPCollectiveSidebandBuffer, 7> moe_fields{};
                        for (std::size_t f = 0; f < moe_fields.size(); ++f)
                        {
                            moe_fields[f] = {
                                .kind = LocalTPCollectiveSidebandKind::Broadcast,
                                .send_buffer = int32_dev + kMoECommitOffsets[f],
                                .recv_buffer = int32_dev + kMoECommitOffsets[f],
                                .element_count = 1u,
                                .dtype = CollectiveDataType::INT32,
                                .root_device_index = moe_root,
                                .name = "moe_commit_" + std::to_string(f),
                            };
                        }

                        // Capture ONE retained graph interleaving LL64/Bulk128 broadcasts, allreduces, and packed metadata.
                        auto capture = gpu.createGraphCapture(stream);
                        rendezvous.arrive_and_wait();
                        {
                            GraphCaptureGuard capture_scope;
                            require(capture->beginCapture(), "beginCapture failed");
                            for (std::size_t s = 0; s < fp32_slices.size(); ++s)
                            {
                                const auto &sl = fp32_slices[s];
                                require(tp->broadcastRawOnStream(
                                            fp32_dev + sl.offset_words, fp32_dev + sl.offset_words,
                                            sl.words, CollectiveDataType::FLOAT32,
                                            sl.root, participant, stream, sl.label),
                                        "captured FP32 broadcast failed");
                                // Interleave LL64 and Bulk128 AllReduce between broadcasts to prove epoch/inbox safety.
                                if (s == 3u)
                                {
                                    require(tp->allreduceOnStream(
                                                &ar_small, "interleaved_ll64_ar",
                                                kAllreduceSmallWords, stream, "fp32"),
                                            "interleaved small allreduce failed");
                                }
                                else if (s == 7u)
                                {
                                    require(tp->allreduceOnStream(
                                                &ar_large, "interleaved_bulk128_ar",
                                                kAllreduceLargeWords, stream, "fp32"),
                                            "interleaved large allreduce failed");
                                }
                            }
                            require(tp->broadcastRawOnStream(
                                        int32_dev + kInt32SingleOffset, int32_dev + kInt32SingleOffset,
                                        kInt32SingleWords, CollectiveDataType::INT32,
                                        0, participant, stream, "bcast_int32_33"),
                                    "captured INT32 broadcast failed");
                            require(tp->collectiveSidebandSpanOnStream(
                                        cond_fields, participant, stream, "packed_condition"),
                                    "captured Condition packed sideband failed");
                            require(tp->collectiveSidebandSpanOnStream(
                                        ver_fields, participant, stream, "packed_verifier_m16"),
                                    "captured Verifier M16 packed sideband failed");
                            require(tp->collectiveSidebandSpanOnStream(
                                        commit_fields, participant, stream, "packed_committed_state"),
                                    "captured CommittedState packed sideband failed");
                            require(tp->collectiveSidebandSpanOnStream(
                                        moe_fields, participant, stream, "packed_committed_state_moe_rounds"),
                                    "captured CommittedStateWithMoERounds packed sideband failed");
                            require(capture->endCapture(), "endCapture failed");
                        }
                        rendezvous.arrive_and_wait();
                        require(capture->instantiate(), "instantiate failed");

                        std::vector<std::uint32_t> fp32_host(fp32_total_words);
                        std::vector<std::uint32_t> fp32_out(fp32_total_words);
                        std::vector<std::uint32_t> fp32_expected(fp32_total_words);
                        std::vector<std::uint32_t> int32_host(kInt32ArenaWords);
                        std::vector<std::uint32_t> int32_out(kInt32ArenaWords);
                        std::vector<std::uint32_t> int32_expected(kInt32ArenaWords);
                        std::vector<float> ar_small_host(kAllreduceSmallWords), ar_small_out(kAllreduceSmallWords);
                        std::vector<float> ar_large_host(kAllreduceLargeWords), ar_large_out(kAllreduceLargeWords);

                        for (int replay = 1; replay <= kReplays; ++replay)
                        {
                            // Poison every word on every rank first (guards MUST remain untouched!).
                            for (std::size_t i = 0; i < fp32_total_words; ++i)
                            {
                                fp32_host[i] = poisonWord(replay, participant, i);
                                fp32_expected[i] = fp32_host[i];
                            }
                            for (std::size_t s = 0; s < fp32_slices.size(); ++s)
                            {
                                const auto &sl = fp32_slices[s];
                                for (std::size_t i = 0; i < sl.words; ++i)
                                {
                                    const std::uint32_t expected_bits = recordedRawWord(replay, s, i);
                                    fp32_expected[sl.offset_words + i] = expected_bits;
                                    if (participant == sl.root)
                                        fp32_host[sl.offset_words + i] = expected_bits;
                                }
                            }

                            for (std::size_t i = 0; i < kInt32ArenaWords; ++i)
                            {
                                int32_host[i] = poisonWord(replay + 100, participant, i);
                                int32_expected[i] = int32_host[i];
                            }
                            auto seedIntSlice = [&](std::size_t offset, std::size_t words, int root, std::size_t tag) {
                                for (std::size_t i = 0; i < words; ++i)
                                {
                                    const std::uint32_t val = recordedRawWord(replay, 100u + tag, i);
                                    int32_expected[offset + i] = val;
                                    if (participant == root)
                                        int32_host[offset + i] = val;
                                }
                            };
                            seedIntSlice(kInt32SingleOffset, kInt32SingleWords, 0, 1u);
                            seedIntSlice(kCondPosOffset, 1u, cond_root, 2u);
                            seedIntSlice(kCondStopOffset, 1u, cond_root, 3u);
                            seedIntSlice(kVerCountOffset, 1u, ver_root, 4u);
                            seedIntSlice(kVerTokensOffset, 16u, ver_root, 5u);
                            seedIntSlice(kVerPosOffset, 16u, ver_root, 6u);
                            for (std::size_t f = 0; f < kCommitOffsets.size(); ++f)
                                seedIntSlice(kCommitOffsets[f], 1u, commit_root, 10u + f);
                            for (std::size_t f = 0; f < kMoECommitOffsets.size(); ++f)
                                seedIntSlice(kMoECommitOffsets[f], 1u, moe_root, 20u + f);

                            for (std::size_t i = 0; i < kAllreduceSmallWords; ++i)
                                ar_small_host[i] = static_cast<float>((participant + 1) * replay) +
                                    static_cast<float>((i % 31u) + 1u) * 0.25f;
                            for (std::size_t i = 0; i < kAllreduceLargeWords; ++i)
                                ar_large_host[i] = static_cast<float>((participant + 1) * replay) -
                                    static_cast<float>((i % 19u) + 1u) * 0.125f;

                            require(backend->hostToDeviceOnStream(fp32_dev, fp32_host.data(),
                                        fp32_total_words * sizeof(std::uint32_t), participant, stream),
                                    "fp32 upload failed");
                            require(backend->hostToDeviceOnStream(int32_dev, int32_host.data(),
                                        kInt32ArenaWords * sizeof(std::uint32_t), participant, stream),
                                    "int32 upload failed");
                            require(backend->hostToDeviceOnStream(ar_small.gpu_data_ptr(), ar_small_host.data(),
                                        kAllreduceSmallWords * sizeof(float), participant, stream),
                                    "ar_small upload failed");
                            require(backend->hostToDeviceOnStream(ar_large.gpu_data_ptr(), ar_large_host.data(),
                                        kAllreduceLargeWords * sizeof(float), participant, stream),
                                    "ar_large upload failed");
                            require(gpu.synchronizeStreamChecked(stream), "replay upload sync failed");

                            rendezvous.arrive_and_wait();
                            require(capture->launch(), "captured graph launch failed");
                            require(backend->deviceToHostOnStream(fp32_out.data(), fp32_dev,
                                        fp32_total_words * sizeof(std::uint32_t), participant, stream),
                                    "fp32 download failed");
                            require(backend->deviceToHostOnStream(int32_out.data(), int32_dev,
                                        kInt32ArenaWords * sizeof(std::uint32_t), participant, stream),
                                    "int32 download failed");
                            require(backend->deviceToHostOnStream(ar_small_out.data(), ar_small.gpu_data_ptr(),
                                        kAllreduceSmallWords * sizeof(float), participant, stream),
                                    "ar_small download failed");
                            require(backend->deviceToHostOnStream(ar_large_out.data(), ar_large.gpu_data_ptr(),
                                        kAllreduceLargeWords * sizeof(float), participant, stream),
                                    "ar_large download failed");
                            require(gpu.synchronizeStreamChecked(stream), "replay download sync failed");

                            if (std::memcmp(fp32_out.data(), fp32_expected.data(),
                                            fp32_total_words * sizeof(std::uint32_t)) != 0)
                            {
                                for (std::size_t i = 0; i < fp32_total_words; ++i)
                                {
                                    if (fp32_out[i] != fp32_expected[i])
                                    {
                                        throw std::runtime_error(
                                            "FP32 broadcast bit mismatch replay=" + std::to_string(replay) +
                                            " rank=" + std::to_string(participant) +
                                            " word=" + std::to_string(i) +
                                            " got=" + std::to_string(fp32_out[i]) +
                                            " expected=" + std::to_string(fp32_expected[i]));
                                    }
                                }
                            }
                            if (std::memcmp(int32_out.data(), int32_expected.data(),
                                            kInt32ArenaWords * sizeof(std::uint32_t)) != 0)
                            {
                                for (std::size_t i = 0; i < kInt32ArenaWords; ++i)
                                {
                                    if (int32_out[i] != int32_expected[i])
                                    {
                                        throw std::runtime_error(
                                            "INT32/packed broadcast bit mismatch replay=" + std::to_string(replay) +
                                            " rank=" + std::to_string(participant) +
                                            " word=" + std::to_string(i) +
                                            " got=" + std::to_string(int32_out[i]) +
                                            " expected=" + std::to_string(int32_expected[i]));
                                    }
                                }
                            }
                            for (std::size_t i = 0; i < kAllreduceSmallWords; ++i)
                            {
                                float expected_sum = 0.0f;
                                for (int r = 0; r < degree; ++r)
                                    expected_sum += static_cast<float>((r + 1) * replay) +
                                        static_cast<float>((i % 31u) + 1u) * 0.25f;
                                if (std::memcmp(&ar_small_out[i], &expected_sum, sizeof(float)) != 0)
                                    throw std::runtime_error("Interleaved LL64 allreduce bit mismatch");
                            }
                            for (std::size_t i = 0; i < kAllreduceLargeWords; ++i)
                            {
                                float expected_sum = 0.0f;
                                for (int r = 0; r < degree; ++r)
                                    expected_sum += static_cast<float>((r + 1) * replay) -
                                        static_cast<float>((i % 19u) + 1u) * 0.125f;
                                if (std::memcmp(&ar_large_out[i], &expected_sum, sizeof(float)) != 0)
                                    throw std::runtime_error("Interleaved Bulk128 allreduce bit mismatch");
                            }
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
TEST(Test__PeerPushBroadcastReplay, CUDA2)
{
    runPeerPushBroadcastCapturedReplay(DeviceId::cuda(0), 2);
}
#endif

#ifdef HAVE_ROCM
TEST(Test__PeerPushBroadcastReplay, ROCm2)
{
    runPeerPushBroadcastCapturedReplay(DeviceId::rocm(0), 2);
}

TEST(Test__PeerPushBroadcastReplay, ROCm4)
{
    runPeerPushBroadcastCapturedReplay(DeviceId::rocm(0), 4);
}
#endif
