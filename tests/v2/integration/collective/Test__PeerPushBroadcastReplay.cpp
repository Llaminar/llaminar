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

    /** @brief Exact IEEE-754 binary32 -> binary16 (RN-even) -> binary32 reference matching GPU __float2half / __half2float. */
    std::uint32_t fp32ViaFp16Bits(float value) noexcept
    {
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        const std::uint32_t sign = (bits >> 16) & 0x8000u;
        const std::uint32_t exp = (bits >> 23) & 0xffu;
        const std::uint32_t mant = bits & 0x007fffffu;
        std::uint16_t h = 0u;
        if (exp == 0xffu)
        {
            h = static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
        }
        else if (exp > 142u)
        {
            h = static_cast<std::uint16_t>(sign | 0x7c00u);
        }
        else if (exp < 113u)
        {
            if (exp < 102u)
            {
                h = static_cast<std::uint16_t>(sign);
            }
            else
            {
                const std::uint32_t full_mant = 0x00800000u | mant;
                const unsigned shift = 126u - exp; // 14..24
                const std::uint32_t half_mant = full_mant >> shift;
                const std::uint32_t rem_mask = (1u << shift) - 1u;
                const std::uint32_t rem = full_mant & rem_mask;
                const std::uint32_t halfway = 1u << (shift - 1u);
                const std::uint32_t round_up = (rem > halfway || (rem == halfway && (half_mant & 1u))) ? 1u : 0u;
                h = static_cast<std::uint16_t>(sign | (half_mant + round_up));
            }
        }
        else
        {
            const std::uint32_t h_exp = exp - 112u;
            const std::uint32_t h_mant = mant >> 13;
            const std::uint32_t rem = mant & 0x1fffu;
            const std::uint32_t round_up = (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) ? 1u : 0u;
            h = static_cast<std::uint16_t>(sign | ((h_exp << 10) + h_mant + round_up));
        }
        // Widen binary16 -> binary32 exactly.
        const std::uint32_t hs = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
        const std::uint32_t he = (h >> 10) & 0x1fu;
        const std::uint32_t hm = h & 0x03ffu;
        if (he == 0u)
        {
            if (hm == 0u)
                return hs;
            std::uint32_t m = hm;
            int e = -14;
            while ((m & 0x0400u) == 0u)
            {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            return hs | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
        }
        if (he == 31u)
            return hs | 0x7f800000u | (hm << 13);
        return hs | ((he + 112u) << 23) | (hm << 13);
    }

    /** @brief Deterministic finite FP32 activation value with non-zero low mantissa bits (forces real FP16 rounding). */
    float recordedActivationValue(int replay, std::size_t slot, std::size_t idx) noexcept
    {
        if (idx == 0u)
            return -0.0f;
        const std::uint32_t h = recordedRawWord(replay + 7, slot + 17u, idx + 3u);
        const int signed_i = static_cast<int>(h & 0xffffu) - 32768;
        return static_cast<float>(signed_i) * 0.00031789143f + static_cast<float>((idx % 13u) - 6) * 0.13719f;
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

        // Build disjoint FP32 lossless broadcast slices separated by 16-word guard stripes,
        // including multi-chunk payloads exceeding rankOrderedPushMaxElements (262,144) up to PF_512 (5.24 MB).
        constexpr std::size_t kGuard = 16u;
        const std::array<std::pair<std::size_t, const char *>, 11> kFP32Cases{{
            {1u, "bcast_fp32_1"},
            {33u, "bcast_fp32_33"},
            {513u, "bcast_fp32_513"},
            {8191u, "bcast_fp32_8191_ll64_edge"},
            {8192u, "bcast_fp32_8192_bulk128_edge"},
            {8193u, "bcast_fp32_8193_bulk128_tail"},
            {10240u, "bcast_fp32_m1_40kb"},
            {81920u, "bcast_fp32_f7_320kb"},
            {163840u, "bcast_fp32_f15_640kb"},
            {262145u, "bcast_fp32_262145_multichunk_edge"},
            {1310720u, "bcast_fp32_pf512_5242880b"},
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

        // Build disjoint FP32->FP16->FP32 activation broadcast slices (LL64 -> Bulk256 -> multi-chunk PF_512).
        // Slices 2 (M=1), 6 (M=8), 7 (M=16), and 9 (M=512) share an identical row 0 (2,560 floats)
        // to prove strict batch-invariant bit-equality on BOTH root and non-root participants.
        constexpr std::size_t kBatchInvariantRowWidth = 2560u;
        const std::array<std::pair<std::size_t, const char *>, 10> kFP16BcastCases{{
            {1u, "bcast_fp16_1_ll64"},
            {33u, "bcast_fp16_33_ll64_odd"},
            {kBatchInvariantRowWidth, "bcast_fp16_m1_row0"},
            {16383u, "bcast_fp16_16383_ll64_edge"},
            {16384u, "bcast_fp16_16384_bulk256_edge"},
            {16385u, "bcast_fp16_16385_bulk256_tail"},
            {8u * kBatchInvariantRowWidth, "bcast_fp16_m8_8rows"},
            {16u * kBatchInvariantRowWidth, "bcast_fp16_m16_16rows"},
            {262145u, "bcast_fp16_262145_multichunk_edge"},
            {512u * kBatchInvariantRowWidth, "bcast_fp16_pf512_512rows"},
        }};
        std::vector<BroadcastSlice> fp16_bcast_slices;
        fp16_bcast_slices.reserve(kFP16BcastCases.size());
        std::size_t fp16_bcast_total_words = kGuard;
        for (std::size_t idx = 0; idx < kFP16BcastCases.size(); ++idx)
        {
            // Keep M=1/M=8/M=16/M=512 16B-aligned while exercising 4B-aligned odd tails on other slices.
            const bool force_unaligned = (idx == 1u || idx == 3u || idx == 5u || idx == 8u);
            const std::size_t offset = fp16_bcast_total_words + (force_unaligned ? 1u : 0u);
            fp16_bcast_slices.push_back({offset, kFP16BcastCases[idx].first, static_cast<int>(idx) % degree, kFP16BcastCases[idx].second});
            fp16_bcast_total_words = ((offset + kFP16BcastCases[idx].first + kGuard + 15u) / 16u) * 16u;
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
                        FP32Tensor fp16_bcast_buf({fp16_bcast_total_words}, device);
                        FP32Tensor ar_small({kAllreduceSmallWords}, device);
                        FP32Tensor ar_large({kAllreduceLargeWords}, device);
                        FP32Tensor ar_fp16({kAllreduceLargeWords}, device);
                        INT32Tensor int32_arena({kInt32ArenaWords}, std::vector<std::int32_t>(kInt32ArenaWords, 0));

                        std::memset(fp32_buf.mutable_data(), 0, fp32_total_words * sizeof(float));
                        std::memset(fp16_bcast_buf.mutable_data(), 0, fp16_bcast_total_words * sizeof(float));
                        std::memset(ar_small.mutable_data(), 0, kAllreduceSmallWords * sizeof(float));
                        std::memset(ar_large.mutable_data(), 0, kAllreduceLargeWords * sizeof(float));
                        std::memset(ar_fp16.mutable_data(), 0, kAllreduceLargeWords * sizeof(float));
                        for (auto *t : std::array<TensorBase *, 6>{
                                 &fp32_buf, &fp16_bcast_buf, &ar_small, &ar_large, &ar_fp16, &int32_arena})
                            require(t->ensureOnDevice(device, stream), "device tensor upload failed");
                        require(gpu.synchronizeStreamChecked(stream), "initial upload sync failed");

                        auto *fp32_dev = static_cast<float *>(fp32_buf.gpu_data_ptr());
                        auto *fp16_bcast_dev = static_cast<float *>(fp16_bcast_buf.gpu_data_ptr());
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
                            for (std::size_t s = 0; s < fp16_bcast_slices.size(); ++s)
                            {
                                const auto &sl = fp16_bcast_slices[s];
                                require(tp->broadcastFP32ViaFP16OnStream(
                                            fp16_bcast_dev + sl.offset_words, fp16_bcast_dev + sl.offset_words,
                                            sl.words, sl.root, participant, stream, sl.label),
                                        "captured FP32-via-FP16 broadcast failed");
                                if (s + 1u == fp16_bcast_slices.size())
                                {
                                    require(tp->allreduceOnStream(
                                                &ar_fp16, "interleaved_fp16_ar_after_pf512_bcast",
                                                kAllreduceLargeWords, stream, "fp16"),
                                            "interleaved FP16 allreduce failed");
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
                        std::vector<std::uint32_t> fp16_bcast_host(fp16_bcast_total_words);
                        std::vector<std::uint32_t> fp16_bcast_out(fp16_bcast_total_words);
                        std::vector<std::uint32_t> fp16_bcast_expected(fp16_bcast_total_words);
                        std::vector<std::uint32_t> int32_host(kInt32ArenaWords);
                        std::vector<std::uint32_t> int32_out(kInt32ArenaWords);
                        std::vector<std::uint32_t> int32_expected(kInt32ArenaWords);
                        std::vector<float> ar_small_host(kAllreduceSmallWords), ar_small_out(kAllreduceSmallWords);
                        std::vector<float> ar_large_host(kAllreduceLargeWords), ar_large_out(kAllreduceLargeWords);
                        std::vector<float> ar_fp16_host(kAllreduceLargeWords), ar_fp16_out(kAllreduceLargeWords);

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

                            for (std::size_t i = 0; i < fp16_bcast_total_words; ++i)
                            {
                                fp16_bcast_host[i] = poisonWord(replay + 50, participant, i);
                                fp16_bcast_expected[i] = fp16_bcast_host[i];
                            }
                            for (std::size_t s = 0; s < fp16_bcast_slices.size(); ++s)
                            {
                                const auto &sl = fp16_bcast_slices[s];
                                const bool shared_row0_case = (s == 2u || s == 6u || s == 7u || s == 9u);
                                for (std::size_t i = 0; i < sl.words; ++i)
                                {
                                    const std::size_t seed_slot = (shared_row0_case && i < kBatchInvariantRowWidth) ? 999u : (200u + s);
                                    const float val = recordedActivationValue(replay, seed_slot, i);
                                    std::uint32_t raw_bits = 0u;
                                    std::memcpy(&raw_bits, &val, sizeof(raw_bits));
                                    fp16_bcast_expected[sl.offset_words + i] = fp32ViaFp16Bits(val);
                                    if (participant == sl.root)
                                        fp16_bcast_host[sl.offset_words + i] = raw_bits;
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
                            {
                                ar_large_host[i] = static_cast<float>((participant + 1) * replay) -
                                    static_cast<float>((i % 19u) + 1u) * 0.125f;
                                ar_fp16_host[i] = static_cast<float>((participant + 1) * (replay & 7)) +
                                    static_cast<float>((i % 15u) + 1u) * 0.25f;
                            }

                            require(backend->hostToDeviceOnStream(fp32_dev, fp32_host.data(),
                                        fp32_total_words * sizeof(std::uint32_t), participant, stream),
                                    "fp32 upload failed");
                            require(backend->hostToDeviceOnStream(fp16_bcast_dev, fp16_bcast_host.data(),
                                        fp16_bcast_total_words * sizeof(std::uint32_t), participant, stream),
                                    "fp16_bcast upload failed");
                            require(backend->hostToDeviceOnStream(int32_dev, int32_host.data(),
                                        kInt32ArenaWords * sizeof(std::uint32_t), participant, stream),
                                    "int32 upload failed");
                            require(backend->hostToDeviceOnStream(ar_small.gpu_data_ptr(), ar_small_host.data(),
                                        kAllreduceSmallWords * sizeof(float), participant, stream),
                                    "ar_small upload failed");
                            require(backend->hostToDeviceOnStream(ar_large.gpu_data_ptr(), ar_large_host.data(),
                                        kAllreduceLargeWords * sizeof(float), participant, stream),
                                    "ar_large upload failed");
                            require(backend->hostToDeviceOnStream(ar_fp16.gpu_data_ptr(), ar_fp16_host.data(),
                                        kAllreduceLargeWords * sizeof(float), participant, stream),
                                    "ar_fp16 upload failed");
                            require(gpu.synchronizeStreamChecked(stream), "replay upload sync failed");

                            rendezvous.arrive_and_wait();
                            require(capture->launch(), "captured graph launch failed");
                            require(backend->deviceToHostOnStream(fp32_out.data(), fp32_dev,
                                        fp32_total_words * sizeof(std::uint32_t), participant, stream),
                                    "fp32 download failed");
                            require(backend->deviceToHostOnStream(fp16_bcast_out.data(), fp16_bcast_dev,
                                        fp16_bcast_total_words * sizeof(std::uint32_t), participant, stream),
                                    "fp16_bcast download failed");
                            require(backend->deviceToHostOnStream(int32_out.data(), int32_dev,
                                        kInt32ArenaWords * sizeof(std::uint32_t), participant, stream),
                                    "int32 download failed");
                            require(backend->deviceToHostOnStream(ar_small_out.data(), ar_small.gpu_data_ptr(),
                                        kAllreduceSmallWords * sizeof(float), participant, stream),
                                    "ar_small download failed");
                            require(backend->deviceToHostOnStream(ar_large_out.data(), ar_large.gpu_data_ptr(),
                                        kAllreduceLargeWords * sizeof(float), participant, stream),
                                    "ar_large download failed");
                            require(backend->deviceToHostOnStream(ar_fp16_out.data(), ar_fp16.gpu_data_ptr(),
                                        kAllreduceLargeWords * sizeof(float), participant, stream),
                                    "ar_fp16 download failed");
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
                            if (std::memcmp(fp16_bcast_out.data(), fp16_bcast_expected.data(),
                                            fp16_bcast_total_words * sizeof(std::uint32_t)) != 0)
                            {
                                for (std::size_t i = 0; i < fp16_bcast_total_words; ++i)
                                {
                                    if (fp16_bcast_out[i] != fp16_bcast_expected[i])
                                    {
                                        throw std::runtime_error(
                                            "FP32-via-FP16 broadcast bit mismatch replay=" + std::to_string(replay) +
                                            " rank=" + std::to_string(participant) +
                                            " word=" + std::to_string(i) +
                                            " got=" + std::to_string(fp16_bcast_out[i]) +
                                            " expected=" + std::to_string(fp16_bcast_expected[i]));
                                    }
                                }
                            }
                            // Batch-invariance check: M=1, M=8, M=16, and M=512 row 0 MUST be bit-identical on every rank.
                            const std::uint32_t *const row0_m1 = fp16_bcast_out.data() + fp16_bcast_slices[2].offset_words;
                            for (const std::size_t idx : std::array<std::size_t, 3>{6u, 7u, 9u})
                            {
                                const std::uint32_t *const row0_other =
                                    fp16_bcast_out.data() + fp16_bcast_slices[idx].offset_words;
                                if (std::memcmp(row0_m1, row0_other, kBatchInvariantRowWidth * sizeof(std::uint32_t)) != 0)
                                {
                                    throw std::runtime_error(
                                        "FP32-via-FP16 broadcast batch-invariance violation replay=" + std::to_string(replay) +
                                        " rank=" + std::to_string(participant) +
                                        " slice=" + std::string(fp16_bcast_slices[idx].label));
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
                            for (std::size_t i = 0; i < kAllreduceLargeWords; ++i)
                            {
                                float expected_sum = 0.0f;
                                for (int r = 0; r < degree; ++r)
                                    expected_sum += static_cast<float>((r + 1) * (replay & 7)) +
                                        static_cast<float>((i % 15u) + 1u) * 0.25f;
                                if (std::memcmp(&ar_fp16_out[i], &expected_sum, sizeof(float)) != 0)
                                    throw std::runtime_error("Interleaved FP16 allreduce after PF_512 broadcast bit mismatch");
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
