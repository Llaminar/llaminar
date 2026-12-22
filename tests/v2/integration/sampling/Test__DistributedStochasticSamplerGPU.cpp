/**
 * @file Test__DistributedStochasticSamplerGPU.cpp
 * @brief Captured CUDA/ROCm Zero-AllGather replay & matched benchmark for Wave-3 H-5
 *        (Track 14A + 11/14B): DistributedTopKTopP, DistributedFullSupportSample,
 *        DistributedStochasticMTPReject, and DeviceSampler CPU contract.
 *
 * Certifies exact 0-ULP / 0-diff equivalence vs full-vocabulary references across:
 *   1. `DeviceSampler::sampleFullSupportFromLocalInfos` & `verifyStochasticMTPRowFromLocalInfos`.
 *   2. Captured `MTPStochasticTargetDistributionStage` (`DistributedTopKTopPDistributionsF32`)
 *      with and without `MTPGreedyPenaltyPolicy` durable + speculative prefix penalties,
 *      dynamic `active_rows` (`16 -> 7 -> 1 -> 0 -> 15 -> 16`), exact `0-ULP` bit-equality
 *      on `(target_token_ids, target_probs)` vs full-vocab `MTPStochasticTargetDistributionStage`.
 *   3. Captured `DistributedFullSupportSampleF32` (`top_k <= 0`, `temperature`, `min_p`, `top_p`,
 *      including `248,320` flat QFN tie witness -> exact `223,488`-token nucleus).
 *   4. Captured `DistributedStochasticMTPRejectF32` (one-hot draft, aligned sharded draft,
 *      and Track 11/14B partition-enclosure `0 B` wire early accept).
 *   5. Matched captured-graph timing at `V = 248,320`, `M = {1, 8, 16}` comparing Full-Vocab
 *      AllGather + Full-Vocab TopKTopP vs H-5 Zero-AllGather kernels.
 */
#include "../../fixtures/backends/OriginalRankLocalNativeReplay.h"
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "collective/DistributedStochasticSamplerGPU.h"
#include "collective/LocalTPContext.h"
#include "collective/RankOrderedPeerPushOptIn.h"
#include "execution/compute_stages/stages/MTPStochasticTargetDistributionStage.h"
#include "execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/orchestrators/DeviceSampler.h"
#include "execution/local_execution/orchestrators/IInferenceRunner.h"
#include "execution/sampling/DistributedStochasticSampler.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/common/SamplingPenaltyRead.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "utils/MPIContext.h"
#include "utils/Sampler.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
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

    /**
     * @brief Launch the distributed full-support sampler on @p device's backend.
     * @details Only the compiled backend's launcher is referenced, so a build
     * with CUDA or ROCm alone links; a device of an uncompiled backend throws.
     */
    bool launchFullSupport(DeviceId device, const DistributedFullSupportSampleParams &params)
    {
#ifdef HAVE_CUDA
        if (device.is_cuda()) return launchCUDADistributedFullSupportSampleF32(params);
#endif
#ifdef HAVE_ROCM
        if (device.is_rocm()) return launchROCmDistributedFullSupportSampleF32(params);
#endif
        (void)params;
        throw std::logic_error("distributed full-support sampler: backend not compiled for this device");
    }

    /** @brief Launch the distributed stochastic MTP rejection on @p device's backend (see launchFullSupport). */
    bool launchMTPReject(DeviceId device, const DistributedStochasticMTPRejectParams &params)
    {
#ifdef HAVE_CUDA
        if (device.is_cuda()) return launchCUDADistributedStochasticMTPRejectF32(params);
#endif
#ifdef HAVE_ROCM
        if (device.is_rocm()) return launchROCmDistributedStochasticMTPRejectF32(params);
#endif
        (void)params;
        throw std::logic_error("distributed MTP rejection: backend not compiled for this device");
    }

    std::uint32_t f32Bits(float v) noexcept
    {
        std::uint32_t b = 0u;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    }

    void verifyDistributedGPU(DeviceId first, int participants)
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

                constexpr int V = 248320;
                const int local_v = V / participants;
                constexpr int M_CAP = 16;
                constexpr int OUT_STRIDE = sampling_math::kMaxTopK;

                // Deterministic host logits [M_CAP, V] (realistic heavy-tail + deliberate ties + flat row).
                std::mt19937 rng(424242u);
                std::normal_distribution<float> dist_norm(0.0f, 3.0f);
                std::vector<float> host_target_full(static_cast<std::size_t>(M_CAP) * V);
                std::vector<float> host_draft_full(static_cast<std::size_t>(M_CAP) * V);
                for (int r = 0; r < M_CAP; ++r)
                {
                    float *trow = host_target_full.data() + static_cast<std::size_t>(r) * V;
                    float *drow = host_draft_full.data() + static_cast<std::size_t>(r) * V;
                    if (r == M_CAP - 1)
                    {
                        // Exact Track 14A flat 248,320 QFN witness on the last row!
                        std::fill_n(trow, V, 1.5f);
                        std::fill_n(drow, V, 1.5f);
                    }
                    else
                    {
                        for (int c = 0; c < V; ++c)
                        {
                            trow[c] = dist_norm(rng);
                            drow[c] = trow[c] + 0.4f * dist_norm(rng);
                        }
                        // Inject realistic peaked winners and deliberate cross-shard ties.
                        const int base = (r * 997) % local_v;
                        for (int p = 0; p < participants; ++p)
                        {
                            trow[p * local_v + base] = 11.25f;
                            trow[p * local_v + ((base + 7) % local_v)] = 10.5f - 0.1f * p;
                            drow[p * local_v + base] = 10.75f + 0.05f * p;
                        }
                    }
                }

                // Speculative + durable penalty history fixture.
                std::vector<std::int32_t> host_counts(V, 0);
                std::vector<std::int32_t> host_branch_tokens(M_CAP, -1);
                for (int r = 0; r < M_CAP; ++r)
                {
                    const int tok = (r * 997) % local_v;
                    host_branch_tokens[static_cast<std::size_t>(r)] = tok;
                    host_counts[static_cast<std::size_t>(tok)] = 2;
                    host_counts[static_cast<std::size_t>(local_v + ((r * 997 + 7) % local_v))] = 1;
                }
                MTPGreedyPenaltyPolicy host_policy{};
                host_policy.repetition_penalty = 1.15f;
                host_policy.frequency_penalty = 0.08f;
                host_policy.presence_penalty = 0.2f;
                host_policy.enabled = 1;

                std::vector<float> host_thresholds(M_CAP);
                std::vector<float> host_accept_u(M_CAP);
                std::vector<float> host_resid_u(M_CAP);
                std::vector<std::int32_t> host_draft_tokens(M_CAP);
                for (int r = 0; r < M_CAP; ++r)
                {
                    host_thresholds[static_cast<std::size_t>(r)] =
                        (r == M_CAP - 1) ? std::nextafter(1.0f, 0.0f) : (0.05f + 0.055f * r);
                    host_accept_u[static_cast<std::size_t>(r)] = (r % 2 == 0) ? 0.05f : 0.92f;
                    host_resid_u[static_cast<std::size_t>(r)] = 0.11f + 0.05f * r;
                    host_draft_tokens[static_cast<std::size_t>(r)] =
                        ((r % participants) * local_v) + ((r * 997) % local_v);
                }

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
                                void *stream = gpu.getOrCreateAuxiliaryStream("dist_stoch_sampler_gpu");
                                require(stream != nullptr, "create stream");
                                auto context = IDeviceContext::create(device, 1);

                                PeerPushBinding binding{};
                                require(tp->exportPeerPushBinding(participant, binding), "exportPeerPushBinding");
                                require(canUseDistributedStochasticPeerPush(binding, M_CAP, device.is_rocm()),
                                        "canUseDistributedStochasticPeerPush");

                                // Allocate persistent GPU tensors.
                                FP32Tensor target_local({M_CAP, static_cast<std::size_t>(local_v)}, device);
                                FP32Tensor draft_local({M_CAP, static_cast<std::size_t>(local_v)}, device);
                                FP32Tensor target_full({M_CAP, static_cast<std::size_t>(V)}, device);
                                FP32Tensor out_dist_ids_f({M_CAP, static_cast<std::size_t>(OUT_STRIDE)}, device);
                                FP32Tensor out_dist_probs({M_CAP, static_cast<std::size_t>(OUT_STRIDE)}, device);
                                FP32Tensor ref_ids_f({M_CAP, static_cast<std::size_t>(OUT_STRIDE)}, device);
                                FP32Tensor ref_probs({M_CAP, static_cast<std::size_t>(OUT_STRIDE)}, device);
                                FP32Tensor topk_vals_scratch({static_cast<std::size_t>(M_CAP * 128 * OUT_STRIDE)}, device);
                                FP32Tensor topk_idxs_scratch({static_cast<std::size_t>(M_CAP * 128 * OUT_STRIDE)}, device);
                                FP32Tensor meta({64}, device);
                                FP32Tensor counts_t({static_cast<std::size_t>(V)}, device);
                                FP32Tensor branch_t({M_CAP}, device);
                                FP32Tensor policy_t({16}, device);
                                FP32Tensor thresh_t({M_CAP}, device);
                                FP32Tensor acc_u_t({M_CAP}, device);
                                FP32Tensor res_u_t({M_CAP}, device);
                                FP32Tensor draft_tok_t({M_CAP}, device);
                                FP32Tensor out_tok_t({M_CAP}, device);
                                FP32Tensor out_acc_t({M_CAP}, device);
                                FP32Tensor out_cut_t({M_CAP}, device);
                                FP32Tensor enc_t({static_cast<std::size_t>(M_CAP * (sizeof(DistributedGPUPartitionEnclosureRow) / sizeof(float)))}, device);

                                for (int r = 0; r < M_CAP; ++r)
                                {
                                    std::memcpy(
                                        target_local.mutable_data() + static_cast<std::size_t>(r) * local_v,
                                        host_target_full.data() + static_cast<std::size_t>(r) * V +
                                            static_cast<std::size_t>(participant) * local_v,
                                        static_cast<std::size_t>(local_v) * sizeof(float));
                                    std::memcpy(
                                        draft_local.mutable_data() + static_cast<std::size_t>(r) * local_v,
                                        host_draft_full.data() + static_cast<std::size_t>(r) * V +
                                            static_cast<std::size_t>(participant) * local_v,
                                        static_cast<std::size_t>(local_v) * sizeof(float));
                                }
                                std::memcpy(target_full.mutable_data(), host_target_full.data(), target_full.size_bytes());
                                std::memcpy(counts_t.mutable_data(), host_counts.data(), counts_t.size_bytes());
                                std::memcpy(branch_t.mutable_data(), host_branch_tokens.data(), branch_t.size_bytes());
                                std::memset(policy_t.mutable_data(), 0, policy_t.size_bytes());
                                std::memcpy(policy_t.mutable_data(), &host_policy, sizeof(host_policy));
                                std::memcpy(thresh_t.mutable_data(), host_thresholds.data(), thresh_t.size_bytes());
                                std::memcpy(acc_u_t.mutable_data(), host_accept_u.data(), acc_u_t.size_bytes());
                                std::memcpy(res_u_t.mutable_data(), host_resid_u.data(), res_u_t.size_bytes());
                                std::memcpy(draft_tok_t.mutable_data(), host_draft_tokens.data(), draft_tok_t.size_bytes());

                                for (auto *t : {&target_local, &draft_local, &target_full, &out_dist_ids_f, &out_dist_probs,
                                                &ref_ids_f, &ref_probs, &topk_vals_scratch, &topk_idxs_scratch, &meta,
                                                &counts_t, &branch_t, &policy_t, &thresh_t, &acc_u_t, &res_u_t,
                                                &draft_tok_t, &out_tok_t, &out_acc_t, &out_cut_t, &enc_t})
                                {
                                    require(t->ensureOnDevice(device, stream), "upload tensor");
                                }
                                require(gpu.synchronizeStreamChecked(stream), "initial upload sync");

                                auto *active_rows_dev = static_cast<std::int32_t *>(meta.gpu_data_ptr());
                                auto *payload_dev = reinterpret_cast<unsigned long long *>(active_rows_dev + 2);

                                // -----------------------------------------------------------------
                                // Test 1: Captured MTPStochasticTargetDistributionStage
                                //         (DistributedTopKTopPDistributionsF32) 0-ULP parity vs full-vocab
                                // -----------------------------------------------------------------
                                for (const bool with_penalties : {false, true})
                                {
                                    for (const int top_k : {1, 40, 256})
                                    {
                                        const float top_p = (top_k == 1) ? 1.0f : 0.95f;
                                        const float temp = 0.7f;

                                        MTPStochasticTargetDistributionStage::Params dist_p;
                                        dist_p.device_id = device;
                                        dist_p.backend = backend;
                                        dist_p.logits_device = static_cast<const float *>(target_full.gpu_data_ptr());
                                        dist_p.first_logit_row = 0;
                                        dist_p.row_count = M_CAP;
                                        dist_p.vocab_size = V;
                                        dist_p.logits_row_stride = V;
                                        dist_p.active_rows_device = active_rows_dev;
                                        dist_p.apply_penalties = with_penalties;
                                        dist_p.verifier_input_tokens_device =
                                            with_penalties ? static_cast<const std::int32_t *>(branch_t.gpu_data_ptr()) : nullptr;
                                        dist_p.generated_token_counts_device =
                                            with_penalties ? static_cast<const std::int32_t *>(counts_t.gpu_data_ptr()) : nullptr;
                                        dist_p.penalty_policy_device =
                                            with_penalties ? policy_t.gpu_data_ptr() : nullptr;
                                        dist_p.top_k = top_k;
                                        dist_p.top_p = top_p;
                                        dist_p.temperature = temp;
                                        dist_p.target_token_ids_device = static_cast<std::int32_t *>(out_dist_ids_f.gpu_data_ptr());
                                        dist_p.target_probs_device = static_cast<float *>(out_dist_probs.gpu_data_ptr());
                                        dist_p.first_target_slot = 0;
                                        dist_p.target_row_stride = OUT_STRIDE;
                                        dist_p.topk_partial_values_device = static_cast<float *>(topk_vals_scratch.gpu_data_ptr());
                                        dist_p.topk_partial_indices_device = static_cast<std::int32_t *>(topk_idxs_scratch.gpu_data_ptr());
                                        dist_p.topk_partial_capacity = topk_vals_scratch.numel();
                                        dist_p.tp_ctx = tp.get();
                                        dist_p.local_logits_device = static_cast<const float *>(target_local.gpu_data_ptr());
                                        dist_p.local_vocab_size = local_v;
                                        dist_p.local_logits_row_stride = local_v;
                                        dist_p.tp_participant = participant;
                                        dist_p.distributed_payload_bytes_device = payload_dev;

                                        MTPStochasticTargetDistributionStage dist_stage(dist_p);
                                        require(dist_stage.prepareGraphLaunch(context.get(), stream), "prepare dist target");

                                        MTPStochasticTargetDistributionStage::Params ref_p = dist_p;
                                        ref_p.tp_ctx = nullptr;
                                        ref_p.local_logits_device = nullptr;
                                        ref_p.local_vocab_size = 0;
                                        ref_p.local_logits_row_stride = 0;
                                        ref_p.tp_participant = -1;
                                        ref_p.distributed_payload_bytes_device = nullptr;
                                        ref_p.target_token_ids_device = static_cast<std::int32_t *>(ref_ids_f.gpu_data_ptr());
                                        ref_p.target_probs_device = static_cast<float *>(ref_probs.gpu_data_ptr());
                                        MTPStochasticTargetDistributionStage ref_stage(ref_p);
                                        require(ref_stage.prepareGraphLaunch(context.get(), stream), "prepare ref target");

                                        // Capture distributed stage graph once and replay across dynamic live counts.
                                        auto dist_cap = gpu.createGraphCapture(stream);
                                        rendezvous.arrive_and_wait();
                                        {
                                            ScopedBackendGraphCapture rec(gpu, *dist_cap, "dist_target_stage", nullptr);
                                            require(rec.begin(), "begin dist target capture");
                                            require(dist_stage.execute(context.get()), "record dist target stage");
                                            rec.finish();
                                        }
                                        require(dist_cap->instantiate(), "instantiate dist target graph");

                                        constexpr std::array<int, 5> live_seq{16, 7, 1, 0, 15};
                                        std::vector<std::int32_t> dist_ids(static_cast<std::size_t>(M_CAP) * OUT_STRIDE);
                                        std::vector<float> dist_pr(static_cast<std::size_t>(M_CAP) * OUT_STRIDE);
                                        std::vector<std::int32_t> ref_ids(static_cast<std::size_t>(M_CAP) * OUT_STRIDE);
                                        std::vector<float> ref_pr(static_cast<std::size_t>(M_CAP) * OUT_STRIDE);

                                        for (const int live : live_seq)
                                        {
                                            const std::array<std::uint32_t, 4> meta_words{
                                                static_cast<std::uint32_t>(live), 0u, 0u, 0u};
                                            require(backend->hostToDeviceOnStream(meta.gpu_data_ptr(), meta_words.data(), sizeof(meta_words), ordinal, stream), "h2d live");
                                            require(gpu.synchronizeStreamChecked(stream), "pre-replay sync");
                                            rendezvous.arrive_and_wait();

                                            require(dist_cap->launch(), "launch dist target");
                                            if (live > 0)
                                                require(ref_stage.execute(context.get()), "exec ref target");
                                            require(backend->deviceToHostOnStream(dist_ids.data(), out_dist_ids_f.gpu_data_ptr(), out_dist_ids_f.size_bytes(), ordinal, stream), "d2h dist ids");
                                            require(backend->deviceToHostOnStream(dist_pr.data(), out_dist_probs.gpu_data_ptr(), out_dist_probs.size_bytes(), ordinal, stream), "d2h dist probs");
                                            require(backend->deviceToHostOnStream(ref_ids.data(), ref_ids_f.gpu_data_ptr(), ref_ids_f.size_bytes(), ordinal, stream), "d2h ref ids");
                                            require(backend->deviceToHostOnStream(ref_pr.data(), ref_probs.gpu_data_ptr(), ref_probs.size_bytes(), ordinal, stream), "d2h ref probs");
                                            require(backend->deviceToHostOnStream(&receipts[participant], payload_dev, sizeof(receipts[participant]), ordinal, stream), "d2h payload");
                                            require(gpu.synchronizeStreamChecked(stream), "post-replay sync");

                                            for (int r = 0; r < live; ++r)
                                            {
                                                for (int k = 0; k < top_k; ++k)
                                                {
                                                    const std::size_t idx = static_cast<std::size_t>(r) * OUT_STRIDE + k;
                                                    if (dist_ids[idx] != ref_ids[idx] ||
                                                        f32Bits(dist_pr[idx]) != f32Bits(ref_pr[idx]))
                                                    {
                                                        throw std::runtime_error(
                                                            "DistributedTopKTopP 0-ULP mismatch: pen=" + std::to_string(with_penalties) +
                                                            " top_k=" + std::to_string(top_k) + " live=" + std::to_string(live) +
                                                            " row=" + std::to_string(r) + " k=" + std::to_string(k) +
                                                            " dist=(" + std::to_string(dist_ids[idx]) + "," + std::to_string(dist_pr[idx]) + ")" +
                                                            " ref=(" + std::to_string(ref_ids[idx]) + "," + std::to_string(ref_pr[idx]) + ")");
                                                    }
                                                }
                                            }
                                            rendezvous.arrive_and_wait();
                                            const unsigned long long expected_wire =
                                                static_cast<unsigned long long>(participants) *
                                                static_cast<unsigned long long>(participants - 1) *
                                                static_cast<unsigned long long>(live) *
                                                static_cast<unsigned long long>(top_k) * 8ULL;
                                            const unsigned long long actual_wire =
                                                std::accumulate(receipts.begin(), receipts.end(), 0ULL);
                                            require(actual_wire == expected_wire, "DistributedTopKTopP wire payload mismatch");
                                            rendezvous.arrive_and_wait();
                                        }
                                        dist_cap->reset();
                                    }
                                }

                                // -----------------------------------------------------------------
                                // Test 2: Captured DistributedFullSupportSampleF32 (top_k <= 0)
                                //         Exact 0-diff vs CPU sampleDistributed across min_p + top_p
                                // -----------------------------------------------------------------
                                for (const float min_p : {0.0f, 0.05f})
                                {
                                    for (const float top_p : {0.9f, 1.0f})
                                    {
                                        DistributedFullSupportSampleParams fs_p{};
                                        fs_p.peer_push = binding;
                                        fs_p.local_logits_device = static_cast<const float *>(target_local.gpu_data_ptr());
                                        fs_p.row_count = M_CAP;
                                        fs_p.local_vocab = local_v;
                                        fs_p.logits_row_stride = local_v;
                                        fs_p.vocab_offset = participant * local_v;
                                        fs_p.active_rows_device = active_rows_dev;
                                        fs_p.temperature = 0.7f;
                                        fs_p.min_p = min_p;
                                        fs_p.top_p = top_p;
                                        fs_p.thresholds_device = static_cast<const float *>(thresh_t.gpu_data_ptr());
                                        fs_p.out_tokens_device = static_cast<std::int32_t *>(out_tok_t.gpu_data_ptr());
                                        fs_p.out_cutoff_keys_device = static_cast<std::uint32_t *>(out_cut_t.gpu_data_ptr());
                                        fs_p.payload_bytes_device = payload_dev;
                                        fs_p.device_ordinal = ordinal;
                                        fs_p.stream = stream;

                                        auto fs_cap = gpu.createGraphCapture(stream);
                                        rendezvous.arrive_and_wait();
                                        {
                                            ScopedBackendGraphCapture rec(gpu, *fs_cap, "dist_full_support", nullptr);
                                            require(rec.begin(), "begin full-support capture");
                                            require(launchFullSupport(device, fs_p), "launch full-support");
                                            rec.finish();
                                        }
                                        require(fs_cap->instantiate(), "instantiate full-support graph");

                                        const std::array<std::uint32_t, 4> meta_words{static_cast<std::uint32_t>(M_CAP), 0u, 0u, 0u};
                                        require(backend->hostToDeviceOnStream(meta.gpu_data_ptr(), meta_words.data(), sizeof(meta_words), ordinal, stream), "h2d fs live");
                                        require(gpu.synchronizeStreamChecked(stream), "pre-fs sync");
                                        rendezvous.arrive_and_wait();

                                        require(fs_cap->launch(), "launch full-support graph");
                                        std::vector<std::int32_t> gpu_tokens(M_CAP, -1);
                                        std::vector<std::uint32_t> gpu_cutoffs(M_CAP, 0u);
                                        require(backend->deviceToHostOnStream(gpu_tokens.data(), out_tok_t.gpu_data_ptr(), out_tok_t.size_bytes(), ordinal, stream), "d2h fs tokens");
                                        require(backend->deviceToHostOnStream(gpu_cutoffs.data(), out_cut_t.gpu_data_ptr(), out_cut_t.size_bytes(), ordinal, stream), "d2h fs cutoffs");
                                        require(gpu.synchronizeStreamChecked(stream), "post-fs sync");

                                        DistributedSamplingConfig cpu_cfg{};
                                        cpu_cfg.temperature = 0.7f;
                                        cpu_cfg.top_k = 0;
                                        cpu_cfg.min_p = min_p;
                                        cpu_cfg.top_p = top_p;
                                        for (int r = 0; r < M_CAP; ++r)
                                        {
                                            DistributedLogitShardView full_view{};
                                            full_view.logits = host_target_full.data() + static_cast<std::size_t>(r) * V;
                                            full_view.count = V;
                                            full_view.vocab_offset = 0;
                                            const auto ref = sampleDistributed({&full_view, 1u}, cpu_cfg, host_thresholds[static_cast<std::size_t>(r)]);
                                            if (gpu_tokens[static_cast<std::size_t>(r)] != ref.token_id)
                                            {
                                                throw std::runtime_error(
                                                    "DistributedFullSupportSample mismatch: min_p=" + std::to_string(min_p) +
                                                    " top_p=" + std::to_string(top_p) + " row=" + std::to_string(r) +
                                                    " gpu=" + std::to_string(gpu_tokens[static_cast<std::size_t>(r)]) +
                                                    " cpu=" + std::to_string(ref.token_id));
                                            }
                                            if (r == M_CAP - 1 && top_p == 0.9f && min_p == 0.0f)
                                                require(gpu_tokens[static_cast<std::size_t>(r)] == 223487,
                                                        "GPU flat 248320 QFN witness did not select token 223487");
                                        }
                                        rendezvous.arrive_and_wait();
                                        fs_cap->reset();
                                    }
                                }

                                // -----------------------------------------------------------------
                                // Test 3: Captured DistributedStochasticMTPRejectF32
                                //         One-hot draft + Aligned sharded draft + Track 11/14B Enclosure
                                // -----------------------------------------------------------------
                                for (const int mode : {0, 1, 2}) // 0=one-hot, 1=aligned, 2=enclosure early-accept
                                {
                                    std::vector<DistributedGPUPartitionEnclosureRow> host_enc(M_CAP);
                                    if (mode == 2)
                                    {
                                        for (int r = 0; r < M_CAP; ++r)
                                        {
                                            // Certified early accept: p_lo = 9.0 / 10.0 = 0.90 >= u_accept for even rows (0.05)
                                            // and u_accept = 0.05 for all rows in enclosure test.
                                            host_enc[static_cast<std::size_t>(r)] = {
                                                .opened_mass = 9.0,
                                                .z_lo = 9.0,
                                                .z_hi = 10.0,
                                                .draft_unnorm_p = 9.5,
                                                .draft_q = 1.0,
                                                .valid = 1,
                                                .reserved = 0,
                                            };
                                        }
                                        std::vector<float> low_u(M_CAP, 0.1f);
                                        require(backend->hostToDeviceOnStream(acc_u_t.gpu_data_ptr(), low_u.data(), acc_u_t.size_bytes(), ordinal, stream), "h2d enc u");
                                        require(backend->hostToDeviceOnStream(enc_t.gpu_data_ptr(), host_enc.data(), sizeof(DistributedGPUPartitionEnclosureRow) * M_CAP, ordinal, stream), "h2d enc");
                                    }
                                    else
                                    {
                                        require(backend->hostToDeviceOnStream(acc_u_t.gpu_data_ptr(), host_accept_u.data(), acc_u_t.size_bytes(), ordinal, stream), "h2d acc u");
                                    }

                                    DistributedStochasticMTPRejectParams rej_p{};
                                    rej_p.peer_push = binding;
                                    rej_p.target_local_logits_device = static_cast<const float *>(target_local.gpu_data_ptr());
                                    rej_p.draft_local_logits_device =
                                        (mode == 1) ? static_cast<const float *>(draft_local.gpu_data_ptr()) : nullptr;
                                    rej_p.row_count = M_CAP;
                                    rej_p.local_vocab = local_v;
                                    rej_p.target_row_stride = local_v;
                                    rej_p.draft_row_stride = local_v;
                                    rej_p.vocab_offset = participant * local_v;
                                    rej_p.active_rows_device = active_rows_dev;
                                    rej_p.temperature = 0.8f;
                                    rej_p.min_p = 0.0f;
                                    rej_p.draft_tokens_device = static_cast<const std::int32_t *>(draft_tok_t.gpu_data_ptr());
                                    rej_p.accept_thresholds_device = static_cast<const float *>(acc_u_t.gpu_data_ptr());
                                    rej_p.residual_thresholds_device = static_cast<const float *>(res_u_t.gpu_data_ptr());
                                    rej_p.enclosures_device =
                                        (mode == 2) ? static_cast<const DistributedGPUPartitionEnclosureRow *>(enc_t.gpu_data_ptr()) : nullptr;
                                    rej_p.out_tokens_device = static_cast<std::int32_t *>(out_tok_t.gpu_data_ptr());
                                    rej_p.out_accepted_device = static_cast<std::int32_t *>(out_acc_t.gpu_data_ptr());
                                    rej_p.payload_bytes_device = payload_dev;
                                    rej_p.device_ordinal = ordinal;
                                    rej_p.stream = stream;

                                    auto rej_cap = gpu.createGraphCapture(stream);
                                    rendezvous.arrive_and_wait();
                                    {
                                        ScopedBackendGraphCapture rec(gpu, *rej_cap, "dist_mtp_reject", nullptr);
                                        require(rec.begin(), "begin reject capture");
                                        require(launchMTPReject(device, rej_p), "launch reject");
                                        rec.finish();
                                    }
                                    require(rej_cap->instantiate(), "instantiate reject graph");

                                    const std::array<std::uint32_t, 4> meta_words{static_cast<std::uint32_t>(M_CAP), 0u, 0u, 0u};
                                    require(backend->hostToDeviceOnStream(meta.gpu_data_ptr(), meta_words.data(), sizeof(meta_words), ordinal, stream), "h2d rej live");
                                    require(gpu.synchronizeStreamChecked(stream), "pre-rej sync");
                                    rendezvous.arrive_and_wait();

                                    require(rej_cap->launch(), "launch reject graph");
                                    std::vector<std::int32_t> gpu_tok(M_CAP, -1);
                                    std::vector<std::int32_t> gpu_acc(M_CAP, -1);
                                    require(backend->deviceToHostOnStream(gpu_tok.data(), out_tok_t.gpu_data_ptr(), out_tok_t.size_bytes(), ordinal, stream), "d2h rej tok");
                                    require(backend->deviceToHostOnStream(gpu_acc.data(), out_acc_t.gpu_data_ptr(), out_acc_t.size_bytes(), ordinal, stream), "d2h rej acc");
                                    require(backend->deviceToHostOnStream(&receipts[participant], payload_dev, sizeof(receipts[participant]), ordinal, stream), "d2h rej payload");
                                    require(gpu.synchronizeStreamChecked(stream), "post-rej sync");

                                    if (mode == 2)
                                    {
                                        for (int r = 0; r < M_CAP; ++r)
                                        {
                                            require(gpu_acc[static_cast<std::size_t>(r)] == 1, "enclosure early accept flag");
                                            require(gpu_tok[static_cast<std::size_t>(r)] == host_draft_tokens[static_cast<std::size_t>(r)],
                                                    "enclosure early accept token");
                                        }
                                        rendezvous.arrive_and_wait();
                                        const unsigned long long wire = std::accumulate(receipts.begin(), receipts.end(), 0ULL);
                                        require(wire == 0ULL, "Track 11/14B certified early accept must transfer 0 wire bytes");
                                    }
                                    else
                                    {
                                        DistributedSamplingConfig cpu_cfg{};
                                        cpu_cfg.temperature = 0.8f;
                                        cpu_cfg.top_k = 0;
                                        cpu_cfg.top_p = 1.0f;
                                        for (int r = 0; r < M_CAP; ++r)
                                        {
                                            DistributedLogitShardView tv{};
                                            tv.logits = host_target_full.data() + static_cast<std::size_t>(r) * V;
                                            tv.count = V;
                                            tv.vocab_offset = 0;
                                            std::vector<DistributedLogitShardView> dv;
                                            if (mode == 1)
                                            {
                                                DistributedLogitShardView d{};
                                                d.logits = host_draft_full.data() + static_cast<std::size_t>(r) * V;
                                                d.count = V;
                                                d.vocab_offset = 0;
                                                dv.push_back(d);
                                            }
                                            const auto ref = verifyDistributedStochasticMTPRow(
                                                {&tv, 1u}, dv,
                                                cpu_cfg,
                                                host_draft_tokens[static_cast<std::size_t>(r)],
                                                host_accept_u[static_cast<std::size_t>(r)],
                                                host_resid_u[static_cast<std::size_t>(r)]);
                                            if ((gpu_acc[static_cast<std::size_t>(r)] != 0) != ref.accepted ||
                                                gpu_tok[static_cast<std::size_t>(r)] != ref.token_id)
                                            {
                                                throw std::runtime_error(
                                                    "DistributedStochasticMTPReject mismatch: mode=" + std::to_string(mode) +
                                                    " row=" + std::to_string(r) +
                                                    " gpu=(acc=" + std::to_string(gpu_acc[static_cast<std::size_t>(r)]) +
                                                    ",tok=" + std::to_string(gpu_tok[static_cast<std::size_t>(r)]) + ")" +
                                                    " cpu=(acc=" + std::to_string(ref.accepted ? 1 : 0) +
                                                    ",tok=" + std::to_string(ref.token_id) + ")");
                                            }
                                        }
                                        rendezvous.arrive_and_wait();
                                    }
                                    rej_cap->reset();
                                }

                                // -----------------------------------------------------------------
                                // Test 4: Matched Captured-Graph Timing Benchmark at V = 248,320
                                //         FullVocab (RankMajor+FullTopK) vs H-5 Zero-AllGather
                                // -----------------------------------------------------------------
                                auto timeCaptured = [&](const std::function<void()> &record_fn, int live_m,
                                                        GraphCaptureDependencyLedger *ledger = nullptr) -> double
                                {
                                    const std::array<std::uint32_t, 4> words{static_cast<std::uint32_t>(live_m), 0u, 0u, 0u};
                                    require(backend->hostToDeviceOnStream(meta.gpu_data_ptr(), words.data(), sizeof(words), ordinal, stream), "bench h2d");
                                    require(gpu.synchronizeStreamChecked(stream), "bench sync");
                                    TransferEngine::requireDeviceInput(&target_local, device, stream);
                                    auto cap = gpu.createGraphCapture(stream);
                                    rendezvous.arrive_and_wait();
                                    {
                                        ScopedBackendGraphCapture rec(gpu, *cap, "h5_bench", ledger);
                                        require(rec.begin(), "bench begin");
                                        record_fn();
                                        rec.finish();
                                    }
                                    require(cap->instantiate(), "bench inst");

                                    constexpr int kWarmup = 25;
                                    constexpr int kIters = 100;
                                    for (int i = 0; i < kWarmup; ++i)
                                        require(cap->launch(), "bench warm");
                                    require(gpu.synchronizeStreamChecked(stream), "bench warm sync");
                                    rendezvous.arrive_and_wait();

                                    const auto t0 = std::chrono::steady_clock::now();
                                    for (int i = 0; i < kIters; ++i)
                                        require(cap->launch(), "bench iter");
                                    require(gpu.synchronizeStreamChecked(stream), "bench iter sync");
                                    const auto t1 = std::chrono::steady_clock::now();
                                    rendezvous.arrive_and_wait();
                                    cap->reset();
                                    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
                                };

                                for (const int live_m : {1, 8, 16})
                                {
                                    DeviceWorkspaceManager ws_bench(device, 64u * 1024u * 1024u);
                                    // Baseline: RankMajorTranspose AllGather + Full-Vocab TopKTopP (k=40)
                                    NativeVocabularyAllGatherStage::Params rm_p;
                                    rm_p.device_id = device;
                                    rm_p.tp_ctx = tp.get();
                                    rm_p.local_logits = &target_local;
                                    rm_p.full_logits = &target_full;
                                    rm_p.rows = DeviceRowRange::deviceCounted(M_CAP, active_rows_dev);
                                    rm_p.local_vocabulary = local_v;
                                    rm_p.vocabulary = V;
                                    rm_p.participant = participant;
                                    rm_p.placement_mode = NativeVocabularyAllGatherStage::PlacementMode::RankMajorTranspose;
                                    rm_p.stage_name = "bench_base_ag";
                                    NativeVocabularyAllGatherStage rm_ag(rm_p);
                                    require(ws_bench.allocate(rm_ag.getWorkspaceRequirements(M_CAP)), "alloc rm ws");
                                    rm_ag.bindWorkspace(&ws_bench);
                                    require(rm_ag.prepareGraphLaunch(context.get(), stream), "prep rm ag");

                                    MTPStochasticTargetDistributionStage::Params full_tp;
                                    full_tp.device_id = device;
                                    full_tp.backend = backend;
                                    full_tp.logits_device = static_cast<const float *>(target_full.gpu_data_ptr());
                                    full_tp.first_logit_row = 0;
                                    full_tp.row_count = M_CAP;
                                    full_tp.vocab_size = V;
                                    full_tp.logits_row_stride = V;
                                    full_tp.active_rows_device = active_rows_dev;
                                    full_tp.top_k = 40;
                                    full_tp.top_p = 0.95f;
                                    full_tp.temperature = 0.7f;
                                    full_tp.target_token_ids_device = static_cast<std::int32_t *>(ref_ids_f.gpu_data_ptr());
                                    full_tp.target_probs_device = static_cast<float *>(ref_probs.gpu_data_ptr());
                                    full_tp.first_target_slot = 0;
                                    full_tp.target_row_stride = OUT_STRIDE;
                                    full_tp.topk_partial_values_device = static_cast<float *>(topk_vals_scratch.gpu_data_ptr());
                                    full_tp.topk_partial_indices_device = static_cast<std::int32_t *>(topk_idxs_scratch.gpu_data_ptr());
                                    full_tp.topk_partial_capacity = topk_vals_scratch.numel();
                                    MTPStochasticTargetDistributionStage full_stage(full_tp);
                                    require(full_stage.prepareGraphLaunch(context.get(), stream), "prep full stage");

                                    MTPStochasticTargetDistributionStage::Params dist_tp = full_tp;
                                    dist_tp.tp_ctx = tp.get();
                                    dist_tp.local_logits_device = static_cast<const float *>(target_local.gpu_data_ptr());
                                    dist_tp.local_vocab_size = local_v;
                                    dist_tp.local_logits_row_stride = local_v;
                                    dist_tp.tp_participant = participant;
                                    dist_tp.target_token_ids_device = static_cast<std::int32_t *>(out_dist_ids_f.gpu_data_ptr());
                                    dist_tp.target_probs_device = static_cast<float *>(out_dist_probs.gpu_data_ptr());
                                    MTPStochasticTargetDistributionStage dist_stage(dist_tp);
                                    require(dist_stage.prepareGraphLaunch(context.get(), stream), "prep dist stage");

                                    GraphCaptureDependencyLedger::StagePlan rm_plan;
                                    rm_plan.stage_identity = &rm_ag;
                                    rm_plan.stage_name = rm_p.stage_name;
                                    rm_plan.external_inputs = {&target_local};
                                    rm_plan.outputs = {&target_full};
                                    GraphCaptureDependencyLedger rm_ledger(device, stream, {rm_plan}, "bench_rm_ag");
                                    const double base_ag_topk_us = timeCaptured([&]() {
                                        {
                                            ScopedGraphCaptureStage scope(&rm_ag);
                                            require(rm_ag.execute(context.get()), "rm ag");
                                            scope.complete();
                                        }
                                        require(full_stage.execute(context.get()), "full topk");
                                    }, live_m, &rm_ledger);
                                    const double full_topk_only_us = timeCaptured([&]() {
                                        require(full_stage.execute(context.get()), "full topk only");
                                    }, live_m);
                                    const double h5_zero_ag_topk_us = timeCaptured([&]() {
                                        require(dist_stage.execute(context.get()), "h5 dist topk");
                                    }, live_m);

                                    DistributedFullSupportSampleParams fs_bench{};
                                    fs_bench.peer_push = binding;
                                    fs_bench.local_logits_device = static_cast<const float *>(target_local.gpu_data_ptr());
                                    fs_bench.row_count = M_CAP;
                                    fs_bench.local_vocab = local_v;
                                    fs_bench.logits_row_stride = local_v;
                                    fs_bench.vocab_offset = participant * local_v;
                                    fs_bench.active_rows_device = active_rows_dev;
                                    fs_bench.temperature = 0.7f;
                                    fs_bench.min_p = 0.05f;
                                    fs_bench.top_p = 0.95f;
                                    fs_bench.thresholds_device = static_cast<const float *>(thresh_t.gpu_data_ptr());
                                    fs_bench.out_tokens_device = static_cast<std::int32_t *>(out_tok_t.gpu_data_ptr());
                                    fs_bench.device_ordinal = ordinal;
                                    fs_bench.stream = stream;
                                    const double h5_full_support_us = timeCaptured([&]() {
                                        require(launchFullSupport(device, fs_bench), "fs bench");
                                    }, live_m);

                                    DistributedStochasticMTPRejectParams rej_bench{};
                                    rej_bench.peer_push = binding;
                                    rej_bench.target_local_logits_device = static_cast<const float *>(target_local.gpu_data_ptr());
                                    rej_bench.draft_local_logits_device = static_cast<const float *>(draft_local.gpu_data_ptr());
                                    rej_bench.row_count = M_CAP;
                                    rej_bench.local_vocab = local_v;
                                    rej_bench.target_row_stride = local_v;
                                    rej_bench.draft_row_stride = local_v;
                                    rej_bench.vocab_offset = participant * local_v;
                                    rej_bench.active_rows_device = active_rows_dev;
                                    rej_bench.temperature = 0.7f;
                                    rej_bench.draft_tokens_device = static_cast<const std::int32_t *>(draft_tok_t.gpu_data_ptr());
                                    rej_bench.accept_thresholds_device = static_cast<const float *>(acc_u_t.gpu_data_ptr());
                                    rej_bench.residual_thresholds_device = static_cast<const float *>(res_u_t.gpu_data_ptr());
                                    rej_bench.out_tokens_device = static_cast<std::int32_t *>(out_tok_t.gpu_data_ptr());
                                    rej_bench.out_accepted_device = static_cast<std::int32_t *>(out_acc_t.gpu_data_ptr());
                                    rej_bench.device_ordinal = ordinal;
                                    rej_bench.stream = stream;
                                    const double h5_reject_us = timeCaptured([&]() {
                                        require(launchMTPReject(device, rej_bench), "rej bench");
                                    }, live_m);

                                    if (participant == 0)
                                    {
                                        std::cout << "[H-5 Track 14A] "
                                                  << (first.is_cuda() ? "CUDA" : "ROCm")
                                                  << " TP" << participants
                                                  << " V=248320 M=" << live_m
                                                  << " | FullAG+FullTopK40=" << std::fixed << std::setprecision(1) << base_ag_topk_us << " us"
                                                  << " | FullTopK40Only=" << full_topk_only_us << " us"
                                                  << " | H5_ZeroAG_TopK40=" << h5_zero_ag_topk_us << " us ("
                                                  << std::setprecision(2) << (base_ag_topk_us / std::max(h5_zero_ag_topk_us, 1e-3)) << "x vs FullAG+TopK, "
                                                  << (full_topk_only_us / std::max(h5_zero_ag_topk_us, 1e-3)) << "x vs FullTopK)"
                                                  << " | H5_FullSupport(minp+topp)=" << std::setprecision(1) << h5_full_support_us << " us"
                                                  << " | H5_MTPReject=" << h5_reject_us << " us\n";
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

TEST(DistributedStochasticSamplerGPU, DeviceSamplerCPUContract)
{
    // Verify DeviceSampler::sampleFullSupportFromLocalInfos & verifyStochasticMTPRowFromLocalInfos
    // on CPU sharded FP32Tensors (including flat 248,320 QFN witness).
    constexpr std::size_t V = 248320;
    constexpr int P = 4;
    constexpr std::size_t local_v = V / P;
    std::vector<std::unique_ptr<FP32Tensor>> shards;
    std::vector<LogitsLocalInfo> infos;
    for (int p = 0; p < P; ++p)
    {
        auto t = std::make_unique<FP32Tensor>(std::vector<std::size_t>{1, local_v}, DeviceId::cpu());
        std::fill_n(t->mutable_data(), local_v, 2.0f);
        LogitsLocalInfo info{};
        info.tensor = t.get();
        info.vocab_local = local_v;
        info.vocab_offset = static_cast<std::size_t>(p) * local_v;
        info.row_stride = local_v;
        info.device = DeviceId::cpu();
        infos.push_back(info);
        shards.push_back(std::move(t));
    }

    SamplingParams sp{};
    sp.temperature = 1.0f;
    sp.top_k = 0;
    sp.top_p = 0.9f;
    DistributedSampleResult stats{};
    const int tok = DeviceSampler::sampleFullSupportFromLocalInfos(
        infos, sp, std::nextafter(1.0f, 0.0f), /*row=*/0, /*min_p=*/0.0f, &stats);
    EXPECT_EQ(tok, 223487);
    EXPECT_TRUE(stats.ok);
    EXPECT_LE(stats.score_probe_rounds, 8);

    // Verify existing bounded sampleFromLocalInfos contract still rejects top_k <= 0.
    EXPECT_EQ(DeviceSampler::sampleFromLocalInfos(infos, sp, 0.5f, 0), -1);

    // Verify DeviceSampler::verifyStochasticMTPRowFromLocalInfos.
    // Against 248,319 background tokens at 2.0f, logit 15.0f yields p(3) = exp(13)/(exp(13)+248319) = 0.6405
    // (non-trivial multi-token nucleus under top_p=0.9f, yet >> u_accept=0.01f).
    shards[0]->mutable_data()[3] = 15.0f;
    const auto rej_acc = DeviceSampler::verifyStochasticMTPRowFromLocalInfos(
        infos, {}, /*draft_token_id=*/3, sp, /*u_accept=*/0.01f, /*u_residual=*/0.5f, /*row=*/0);
    EXPECT_TRUE(rej_acc.accepted);
    EXPECT_EQ(rej_acc.token_id, 3);

    const auto rej_rec = DeviceSampler::verifyStochasticMTPRowFromLocalInfos(
        infos, {}, /*draft_token_id=*/5, sp, /*u_accept=*/0.99f, /*u_residual=*/0.0001f, /*row=*/0);
    EXPECT_FALSE(rej_rec.accepted);
    EXPECT_NE(rej_rec.token_id, 5);
}

#ifdef HAVE_CUDA
TEST(DistributedStochasticSamplerGPU, CUDA2) { verifyDistributedGPU(DeviceId::cuda(0), 2); }
#endif

#ifdef HAVE_ROCM
TEST(DistributedStochasticSamplerGPU, ROCm2) { verifyDistributedGPU(DeviceId::rocm(0), 2); }
TEST(DistributedStochasticSamplerGPU, ROCm4) { verifyDistributedGPU(DeviceId::rocm(0), 4); }
#endif
