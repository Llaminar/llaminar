/**
 * @file Test__NativeVocabularyDirectAllGather.cpp
 * @brief Captured CUDA/ROCm replay & matched benchmark for Wave-3 H-4 (Track 25B)
 *        Direct Row-Major PeerPush Vocabulary AllGather (`0B` transpose workspace).
 *
 * Proves:
 *   1. `PlacementMode::DirectPeerPush` requires `0 B` workspace (`getWorkspaceRequirements`
 *      returns empty, `stage.bindWorkspace(nullptr)` succeeds).
 *   2. 20 poisoned captured-graph replays across `live_rows = {16, 7, 1, 0, 15, ...}` preserve
 *      every raw 32-bit pattern (signed zero, NaN payloads) and leave inactive tail untouched
 *      at both odd (`257`) and full QFN (`248,320 / P`) column widths.
 *   3. Exact wire byte extent: `P * (P - 1) * live * local_vocab * 4` bytes.
 *   4. 100% PeerPush epoch/inbox interoperability when interleaved with `allReduceFP32`.
 *   5. Matched captured-graph timing: `RankMajorTranspose` vs `DirectPeerPush` at `V = 248,320`,
 *      `M = {1, 8, 16}`.
 */
#include "../../fixtures/backends/OriginalRankLocalNativeReplay.h"
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "collective/LocalTPContext.h"
#include "collective/NativeCollectiveRows.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "collective/VocabularyGatherWorkspaceContract.h"
#include "execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/MPIContext.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace llaminar2;

namespace
{
    void require(bool cond, const char *msg)
    {
        if (!cond)
            throw std::runtime_error(msg);
    }

    std::uint8_t patternByte(int rank, int replay, std::size_t coord)
    {
        constexpr std::array<std::uint8_t, 16> special{
            0, 0, 0, 128, 1, 0, 192, 127,
            0, 0, 128, 255, 255, 255, 255, 255};
        if (coord < special.size())
            return special[(coord + static_cast<std::size_t>(rank + replay)) % special.size()];
        return static_cast<std::uint8_t>(coord * 37u + static_cast<std::size_t>(rank) * 101u +
                                         static_cast<std::size_t>(replay) * 17u);
    }

    void verifyDirectAndBenchmark(DeviceId first, int participants)
    {
        test::originalRankLocalReplay(
            first.is_cuda() ? DeviceType::CUDA : DeviceType::ROCm,
            participants,
            [&](const auto &cohort)
            {
                auto *backend = getBackendFor(first);
                ASSERT_NE(backend, nullptr);
                ASSERT_GE(participants, 2);
                ASSERT_GE(backend->deviceCount(), participants);

                std::vector<DeviceId> devices;
                std::vector<GlobalDeviceAddress> membership;
                for (int ordinal = participants - 1; ordinal >= 0; --ordinal)
                {
                    devices.push_back(cohort[ordinal]);
                    membership.push_back(GlobalDeviceAddress::fromLocalDeviceId(devices.back()));
                }
                const auto collective_backend =
                    first.is_cuda() ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL;
                auto tp = createLocalTPContext(
                    membership, {}, collective_backend, RankOrderedQuotePolicy::MeasuredDomain);
                ASSERT_NE(tp, nullptr);
                const auto bom = CollectiveMemoryEstimator::localTP(16, 248320, collective_backend);
                const auto quote = tp->rankOrderedResources();
                PhysicalMemoryPlanBuilder mem_plan;
                std::size_t host_bytes = 0u;
                for (int i = 0; i < participants; ++i)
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
                    mem_plan.add({0, devices[i], dev_bytes, dev_bytes},
                                 PhysicalMemoryOwner::LocalCollective, dev_bytes);
                }
                if (host_bytes > 0u)
                {
                    mem_plan.add({0, DeviceId::cpu(), host_bytes, host_bytes},
                                 PhysicalMemoryOwner::LocalCollective, host_bytes);
                }
                auto authority = std::make_shared<PhysicalMemoryAuthority>(
                    std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(mem_plan.build()), 0);
                ASSERT_TRUE(tp->reserveCollectiveResources(
                    bom.backend_payload_capacity_bytes, bom.fp16_scratch_elements, authority));
                ASSERT_TRUE(tp->supportsPeerPushRowShardedOnStream());

                std::barrier rendezvous(participants);
                std::vector<std::exception_ptr> errors(participants);
                std::vector<unsigned long long> receipts(participants, 0ULL);
                std::vector<std::thread> workers(participants);

                for (int participant = 0; participant < participants; ++participant)
                {
                    workers[participant] = std::thread([&, participant]
                    {
                        try
                        {
                            auto &gpu = GPUDeviceContextPool::instance().getContext(devices[participant]);
                            gpu.submitAndWait([&]
                            {
                                const auto device = devices[participant];
                                const int ordinal = device.gpu_ordinal();
                                void *stream = gpu.getOrCreateAuxiliaryStream("vocab_direct_allgather_replay");
                                require(stream != nullptr, "auxiliary stream creation failed");
                                auto context = IDeviceContext::create(device, 1);

                                // 1. Bit-exact poisoned replay across odd (257) and full QFN (248320/P) widths
                                //    with 0B transpose workspace + interleaved PeerPush AllReduce.
                                const std::array<int, 2> test_columns{257, 248320 / participants};
                                for (const int columns : test_columns)
                                {
                                    constexpr int capacity = 16;
                                    const std::size_t local_cols = static_cast<std::size_t>(columns);
                                    const std::size_t full_cols = local_cols * static_cast<std::size_t>(participants);
                                    FP32Tensor local({static_cast<std::size_t>(capacity + 2), local_cols}, device);
                                    FP32Tensor full({static_cast<std::size_t>(capacity + 2), full_cols}, device);
                                    FP32Tensor metadata({4}, device);
                                    FP32Tensor ar_buf({4096}, device);
                                    for (auto *t : {&local, &full, &metadata, &ar_buf})
                                    {
                                        std::fill_n(t->mutable_data(), t->numel(), 0.0f);
                                        require(t->ensureOnDevice(device, stream), "upload fixture");
                                    }
                                    auto *count_dev = static_cast<std::int32_t *>(metadata.gpu_data_ptr());
                                    auto *counter_dev = reinterpret_cast<unsigned long long *>(count_dev + 2);

                                    NativeVocabularyAllGatherStage::Params decl;
                                    decl.device_id = device;
                                    decl.tp_ctx = tp.get();
                                    decl.local_logits = &local;
                                    decl.full_logits = &full;
                                    decl.rows = DeviceRowRange::deviceCounted(capacity, count_dev);
                                    decl.local_vocabulary = columns;
                                    decl.vocabulary = participants * columns;
                                    decl.participant = participant;
                                    decl.placement_mode = NativeVocabularyAllGatherStage::PlacementMode::DirectPeerPush;
                                    decl.stage_name = "lm_head_direct_allgather";
                                    decl.payload_bytes = counter_dev;

                                    NativeVocabularyAllGatherStage stage(decl);
                                    require(stage.getWorkspaceRequirements(capacity).buffers.empty(),
                                            "DirectPeerPush must require 0B transpose workspace");
                                    stage.bindWorkspace(nullptr);
                                    require(stage.prepareGraphLaunch(context.get(), stream), "prepare direct launch");
                                    require(gpu.synchronizeStreamChecked(stream), "fixture init sync");
                                    TransferEngine::requireDeviceInput(&local, device, stream);

                                    GraphCaptureDependencyLedger::StagePlan plan;
                                    plan.stage_identity = &stage;
                                    plan.stage_name = decl.stage_name;
                                    plan.external_inputs = {&local};
                                    plan.outputs = {&full};
                                    GraphCaptureDependencyLedger ledger(device, stream, {plan}, "vocab_direct");
                                    auto capture = gpu.createGraphCapture(stream);
                                    rendezvous.arrive_and_wait();
                                    ScopedBackendGraphCapture rec(gpu, *capture, "vocab_direct", &ledger);
                                    require(rec.begin(), "begin direct capture");
                                    {
                                        ScopedGraphCaptureStage scope(&stage);
                                        require(stage.execute(context.get()), "record direct vocab allgather");
                                        scope.complete();
                                    }
                                    rec.finish();
                                    require(capture->instantiate(), "instantiate direct vocab graph");

                                    constexpr std::array<int, 10> lengths{16, 7, 1, 0, 15, 3, 8, 0, 12, 16};
                                    std::vector<std::uint8_t> sent(local.size_bytes(), 0x5a);
                                    std::vector<std::uint8_t> received(full.size_bytes(), 0xa5);
                                    std::vector<std::uint8_t> expected(full.size_bytes(), 0xa5);
                                    std::vector<float> ar_host(4096, 0.0f);

                                    for (int replay = 0; replay < static_cast<int>(lengths.size()); ++replay)
                                    {
                                        const int live = lengths[static_cast<std::size_t>(replay)];
                                        std::fill(sent.begin(), sent.end(), 0x5a);
                                        std::fill(received.begin(), received.end(), 0xa5);
                                        const std::size_t live_bytes =
                                            static_cast<std::size_t>(live) * local_cols * sizeof(float);
                                        for (std::size_t i = 0; i < live_bytes; ++i)
                                            sent[i] = patternByte(participant, replay, i);
                                        const std::array<std::uint32_t, 4> words{
                                            static_cast<std::uint32_t>(live), 0u, 0u, 0u};
                                        require(backend->hostToDeviceOnStream(local.gpu_data_ptr(), sent.data(), sent.size(), ordinal, stream), "h2d local");
                                        require(backend->hostToDeviceOnStream(full.gpu_data_ptr(), received.data(), received.size(), ordinal, stream), "poison full");
                                        require(backend->hostToDeviceOnStream(metadata.gpu_data_ptr(), words.data(), sizeof(words), ordinal, stream), "h2d meta");

                                        // Interleave a PeerPush AllReduce on odd replays to prove 100% epoch/inbox interop.
                                        if ((replay & 1) == 1)
                                        {
                                            std::fill(ar_host.begin(), ar_host.end(), static_cast<float>(participant + 1));
                                            require(backend->hostToDeviceOnStream(ar_buf.gpu_data_ptr(), ar_host.data(), ar_buf.size_bytes(), ordinal, stream), "h2d ar");
                                            require(gpu.synchronizeStreamChecked(stream), "pre-ar sync");
                                            rendezvous.arrive_and_wait();
                                            require(tp->nativeRowsOnStream(
                                                        NativeRowCollective::AllReduce,
                                                        ar_buf.gpu_data_ptr(), ar_buf.gpu_data_ptr(),
                                                        NativeCollectiveRows(DeviceRowRange::fullyActive(1), 4096u),
                                                        CollectiveDataType::FLOAT32, CollectiveOp::ALLREDUCE_SUM,
                                                        participant, stream, "interleaved_peerpush_ar"),
                                                    "interleaved PeerPush allreduce failed");
                                            require(backend->deviceToHostOnStream(ar_host.data(), ar_buf.gpu_data_ptr(), ar_buf.size_bytes(), ordinal, stream), "d2h ar");
                                            require(gpu.synchronizeStreamChecked(stream), "post-ar sync");
                                            const float expected_sum = static_cast<float>(participants * (participants + 1) / 2);
                                            require(ar_host[0] == expected_sum && ar_host[4095] == expected_sum,
                                                    "interleaved allreduce value mismatch");
                                        }

                                        rendezvous.arrive_and_wait();
                                        require(capture->launch(), "launch direct vocab allgather");
                                        require(backend->deviceToHostOnStream(received.data(), full.gpu_data_ptr(), received.size(), ordinal, stream), "d2h full");
                                        require(backend->deviceToHostOnStream(&receipts[participant], counter_dev, sizeof(receipts[participant]), ordinal, stream), "d2h receipt");
                                        require(gpu.synchronizeStreamChecked(stream), "replay sync");

                                        std::fill(expected.begin(), expected.end(), 0xa5);
                                        for (int row = 0; row < live; ++row)
                                            for (int rk = 0; rk < participants; ++rk)
                                                for (std::size_t cb = 0; cb < local_cols * sizeof(float); ++cb)
                                                    expected[(static_cast<std::size_t>(row) * participants + rk) * local_cols * sizeof(float) + cb] =
                                                        patternByte(rk, replay, static_cast<std::size_t>(row) * local_cols * sizeof(float) + cb);
                                        require(received == expected, "DirectPeerPush bit-exact output or inactive tail mismatch");

                                        rendezvous.arrive_and_wait();
                                        const unsigned long long expected_payload =
                                            static_cast<unsigned long long>(participants) *
                                            static_cast<unsigned long long>(participants - 1) *
                                            static_cast<unsigned long long>(live) *
                                            static_cast<unsigned long long>(local_cols) * sizeof(float);
                                        const unsigned long long actual_payload =
                                            std::accumulate(receipts.begin(), receipts.end(), 0ULL);
                                        require(actual_payload == expected_payload, "DirectPeerPush payload_bytes mismatch");
                                        rendezvous.arrive_and_wait();
                                    }
                                    capture->reset();
                                }

                                // 2. Matched captured-graph timing: RankMajorTranspose vs DirectPeerPush
                                //    at V = 248,320 across M = {1, 8, 16}.
                                const int qfn_local = 248320 / participants;
                                constexpr int bench_cap = 16;
                                FP32Tensor local_b({bench_cap, static_cast<std::size_t>(qfn_local)}, device);
                                FP32Tensor full_b({bench_cap, 248320u}, device);
                                FP32Tensor meta_b({4}, device);
                                std::fill_n(local_b.mutable_data(), local_b.numel(), 0.25f);
                                std::fill_n(full_b.mutable_data(), full_b.numel(), 0.0f);
                                std::fill_n(meta_b.mutable_data(), meta_b.numel(), 0.0f);
                                require(local_b.ensureOnDevice(device, stream), "bench local");
                                require(full_b.ensureOnDevice(device, stream), "bench full");
                                require(meta_b.ensureOnDevice(device, stream), "bench meta");
                                auto *count_b = static_cast<std::int32_t *>(meta_b.gpu_data_ptr());

                                auto benchMode = [&](NativeVocabularyAllGatherStage::PlacementMode mode, int live_m) -> double
                                {
                                    DeviceWorkspaceManager ws_b(device, 64u * 1024u * 1024u);
                                    NativeVocabularyAllGatherStage::Params p;
                                    p.device_id = device;
                                    p.tp_ctx = tp.get();
                                    p.local_logits = &local_b;
                                    p.full_logits = &full_b;
                                    p.rows = DeviceRowRange::deviceCounted(bench_cap, count_b);
                                    p.local_vocabulary = qfn_local;
                                    p.vocabulary = 248320;
                                    p.participant = participant;
                                    p.placement_mode = mode;
                                    p.stage_name = (mode == NativeVocabularyAllGatherStage::PlacementMode::DirectPeerPush)
                                                       ? "bench_direct"
                                                       : "bench_rankmajor";
                                    NativeVocabularyAllGatherStage st(p);
                                    if (mode == NativeVocabularyAllGatherStage::PlacementMode::RankMajorTranspose)
                                    {
                                        require(ws_b.allocate(st.getWorkspaceRequirements(bench_cap)), "alloc bench ws");
                                        st.bindWorkspace(&ws_b);
                                    }
                                    else
                                    {
                                        st.bindWorkspace(nullptr);
                                    }
                                    require(st.prepareGraphLaunch(context.get(), stream), "prepare bench launch");
                                    const std::array<std::uint32_t, 4> words{static_cast<std::uint32_t>(live_m), 0u, 0u, 0u};
                                    require(backend->hostToDeviceOnStream(meta_b.gpu_data_ptr(), words.data(), sizeof(words), ordinal, stream), "bench live");
                                    require(gpu.synchronizeStreamChecked(stream), "bench pre-capture sync");
                                    TransferEngine::requireDeviceInput(&local_b, device, stream);

                                    GraphCaptureDependencyLedger::StagePlan plan;
                                    plan.stage_identity = &st;
                                    plan.stage_name = p.stage_name;
                                    plan.external_inputs = {&local_b};
                                    plan.outputs = {&full_b};
                                    GraphCaptureDependencyLedger ledger(device, stream, {plan}, "bench_vocab");
                                    auto cap = gpu.createGraphCapture(stream);
                                    rendezvous.arrive_and_wait();
                                    ScopedBackendGraphCapture rec(gpu, *cap, "bench_vocab", &ledger);
                                    require(rec.begin(), "bench begin");
                                    {
                                        ScopedGraphCaptureStage scope(&st);
                                        require(st.execute(context.get()), "bench record");
                                        scope.complete();
                                    }
                                    rec.finish();
                                    require(cap->instantiate(), "bench instantiate");

                                    constexpr int kWarmup = 30;
                                    constexpr int kIters = 100;
                                    for (int i = 0; i < kWarmup; ++i)
                                        require(cap->launch(), "bench warmup");
                                    require(gpu.synchronizeStreamChecked(stream), "bench warmup sync");
                                    rendezvous.arrive_and_wait();

                                    const auto t0 = std::chrono::steady_clock::now();
                                    for (int i = 0; i < kIters; ++i)
                                        require(cap->launch(), "bench timed launch");
                                    require(gpu.synchronizeStreamChecked(stream), "bench timed sync");
                                    const auto t1 = std::chrono::steady_clock::now();
                                    rendezvous.arrive_and_wait();
                                    cap->reset();
                                    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
                                };

                                for (const int live_m : {1, 8, 16})
                                {
                                    const double rm_us = benchMode(NativeVocabularyAllGatherStage::PlacementMode::RankMajorTranspose, live_m);
                                    const double dp_us = benchMode(NativeVocabularyAllGatherStage::PlacementMode::DirectPeerPush, live_m);
                                    if (participant == 0)
                                    {
                                        const double wire_mb =
                                            static_cast<double>(participants - 1) * live_m * qfn_local * 4.0 / (1024.0 * 1024.0);
                                        const double rm_gbps = (wire_mb / 1024.0) / (rm_us * 1e-6);
                                        const double dp_gbps = (wire_mb / 1024.0) / (dp_us * 1e-6);
                                        std::cout << "[H-4 Track 25B] "
                                                  << (first.is_cuda() ? "CUDA" : "ROCm")
                                                  << " TP" << participants
                                                  << " V=248320 M=" << live_m
                                                  << " | RankMajor+Transpose=" << std::fixed << std::setprecision(1) << rm_us << " us (" << rm_gbps << " GB/s)"
                                                  << " | DirectPeerPush=" << dp_us << " us (" << dp_gbps << " GB/s)"
                                                  << " | Delta=" << std::showpos << (dp_us - rm_us) << std::noshowpos << " us"
                                                  << " (" << std::setprecision(2) << (rm_us / std::max(dp_us, 1e-3)) << "x)\n";
                                    }
                                }
                            });
                        }
                        catch (...)
                        {
                            errors[participant] = std::current_exception();
                            tp->requestAbort();
                            rendezvous.arrive_and_drop();
                        }
                    });
                }
                for (auto &w : workers)
                    w.join();
                for (const auto &err : errors)
                {
                    if (err)
                    {
                        try { std::rethrow_exception(err); }
                        catch (const std::exception &ex) { ADD_FAILURE() << ex.what(); }
                    }
                }
            });
    }
} // namespace

#ifdef HAVE_CUDA
TEST(NativeVocabularyDirectAllGather, CUDA2) { verifyDirectAndBenchmark(DeviceId::cuda(0), 2); }
#endif

#ifdef HAVE_ROCM
TEST(NativeVocabularyDirectAllGather, ROCm2) { verifyDirectAndBenchmark(DeviceId::rocm(0), 2); }
TEST(NativeVocabularyDirectAllGather, ROCm4) { verifyDirectAndBenchmark(DeviceId::rocm(0), 4); }
#endif
