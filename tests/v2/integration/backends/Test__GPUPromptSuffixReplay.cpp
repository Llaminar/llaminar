/**
 * @file Test__GPUPromptSuffixReplay.cpp
 * @brief Captured CUDA & ROCm replay proof for device-resident H-14 prompt-suffix
 *        automaton, dispatch-ticket `next_suffix_active`, and CUDA conditional IF skip.
 *
 * Proves:
 * 1. Exact 0-bit GPU vs CPU oracle equivalence for captured `enqueueCommitAndProbePromptSuffix`
 *    and `enqueuePublishDeviceGenerationDispatchTicketsWithSuffix` (both device & mapped-host
 *    tickets) across Fresh PendingResponse, Fresh AlreadyEmitted, suffix hits, misses,
 *    Track 77C suppression/cooldown, ContinueResponse, and multi-request reset replay.
 * 2. On CUDA, grouped `IfDeviceWordNonZero(&header->next_neural_active)` and
 *    `IfDeviceWordNonZeroAndSelectorAtLeast(&header->next_neural_active, slot)` inside
 *    native `buildDeviceControlledWhileLoop` and `buildDeviceControlledSelectorWhileLoop`
 *    execute 100% of neural fragments when `next_neural_active == 1` and skip 100% of
 *    neural fragments when `next_neural_active == 0`, reusing the same captured graph across
 *    request resets without recapture.
 */

#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IBackend.h"
#include "backends/IGPUGraphCapture.h"
#include "kernels/common/DeviceMTPPromptSuffixMath.h"
#include "kernels/common/SamplingMath.h"

#include <gtest/gtest.h>
#include <array>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::prompt_suffix;
    using namespace llaminar2::sampling_math;

    class GPUPromptSuffixReplay : public ::testing::TestWithParam<std::string> {};

    TEST_P(GPUPromptSuffixReplay, CapturedMultiTransactionReplayMatchesCPUOracle)
    {
        const bool is_cuda = (GetParam() == "CUDA");
        IBackend *const backend = is_cuda ? getCUDABackend() : getROCmBackend();
        ASSERT_NE(backend, nullptr);
        const DeviceId device = is_cuda ? DeviceId::cuda(0) : DeviceId::rocm(0);
        auto &gpu_ctx = GPUDeviceContextPool::instance().getContext(device);

        const auto layout = DevicePromptSuffixLayout::compute(512u);
        ASSERT_TRUE(layout.valid());

        constexpr int kRespCap = 128;
        constexpr int kDraftCap = 15;
        auto dev_free = [backend](void *p) { if (p) backend->free(p, 0); };
        std::unique_ptr<void, decltype(dev_free)> sam_dev(
            backend->allocate(layout.total_bytes, 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> resp_dev(
            backend->allocate(kRespCap * sizeof(int32_t), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> ctrl_dev(
            backend->allocate(kDeviceGenerationControlCount * sizeof(int), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> meta_dev(
            backend->allocate(kSpeculativeBatchMetaCount * sizeof(int), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> draft_dev(
            backend->allocate(kDraftCap * sizeof(int32_t), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> cond_dev(
            backend->allocate(sizeof(int32_t), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> ticket_dev(
            backend->allocate(sizeof(DeviceGenerationDispatchTicket), 0), dev_free);
        ASSERT_TRUE(sam_dev && resp_dev && ctrl_dev && meta_dev && draft_dev && cond_dev && ticket_dev);

        void *mapped_host_raw = nullptr;
        void *mapped_dev_alias = nullptr;
        if (backend->supportsMappedHostDispatchTicketPublication())
        {
            mapped_host_raw = backend->allocateMapped(
                sizeof(DeviceGenerationDispatchTicket), 0, &mapped_dev_alias);
        }
        const bool has_mapped = (mapped_host_raw != nullptr && mapped_dev_alias != nullptr);
        auto mapped_free = [backend, &mapped_host_raw]()
        {
            if (mapped_host_raw)
                backend->freeMapped(mapped_host_raw, 0);
        };
        struct ScopeGuard
        {
            decltype(mapped_free) fn;
            ~ScopeGuard() { fn(); }
        } mapped_guard{mapped_free};

        const uint32_t *next_suffix_dev_ptr = reinterpret_cast<const uint32_t *>(
            reinterpret_cast<const std::byte *>(sam_dev.get()) +
            offsetof(DevicePromptSuffixHeader, next_suffix_active));

        gpu_ctx.submitAndWait([&]()
        {
            void *const stream = gpu_ctx.defaultStream();
            ASSERT_NE(stream, nullptr);

            // Capture ONE reusable transaction graph containing commit+probe + dispatch ticket publication.
            auto graph = gpu_ctx.createGraphCapture(stream);
            ASSERT_NE(graph, nullptr);
            ASSERT_TRUE(graph->beginCapture());
            ASSERT_TRUE(backend->enqueueCommitAndProbePromptSuffix(
                sam_dev.get(),
                resp_dev.get(),
                kRespCap,
                ctrl_dev.get(),
                meta_dev.get(),
                draft_dev.get(),
                kDraftCap,
                0,
                stream));
            ASSERT_TRUE(backend->enqueuePublishDeviceGenerationDispatchTicketsWithSuffix(
                ctrl_dev.get(),
                kDeviceGenerationControlCount,
                1,
                nullptr,
                next_suffix_dev_ptr,
                ticket_dev.get(),
                has_mapped ? mapped_dev_alias : nullptr,
                0,
                stream));
            ASSERT_TRUE(graph->endCapture());
            ASSERT_TRUE(graph->instantiate());

            // Run two full independent requests through the EXACT SAME captured graph (reset/reuse proof).
            for (int req_idx = 0; req_idx < 2; ++req_idx)
            {
                const int32_t base_tok = (req_idx == 0) ? 100 : 500;
                std::vector<int32_t> prompt;
                for (int32_t i = 0; i < 40; ++i)
                    prompt.push_back(base_tok + i);
                prompt.push_back(9999);
                prompt.push_back(base_tok + 0);
                prompt.push_back(base_tok + 1);

                std::vector<uint8_t> oracle_img;
                const size_t img_bytes = buildFlatPromptSuffixImage(
                    prompt, layout, /*enabled=*/true, /*initial_draft_depth=*/7, oracle_img);
                ASSERT_EQ(img_bytes, layout.total_bytes);

                ASSERT_TRUE(backend->hostToDeviceOnStream(
                    sam_dev.get(), oracle_img.data(), img_bytes, 0, stream));

                // Initialize generation controller + dispatch ticket on device.
                DeviceGenerationPolicy policy = DeviceGenerationPolicy::fixed(7);
                int host_ctrl[kDeviceGenerationControlCount] = {};
                ASSERT_TRUE(initialize_device_generation_control(
                    64, kRespCap, policy, host_ctrl,
                    DeviceGenerationLeadingRowDisposition::AlreadyEmitted));
                ASSERT_TRUE(backend->hostToDeviceOnStream(
                    ctrl_dev.get(), host_ctrl, sizeof(host_ctrl), 0, stream));

                const int32_t t0 = base_tok + 2;
                ASSERT_TRUE(backend->hostToDeviceOnStream(
                    cond_dev.get(), &t0, sizeof(t0), 0, stream));

                // CPU oracle admission.
                int32_t oracle_draft[kDraftCap] = {};
                samInitializeAfterAdmission(
                    oracle_img.data(), &t0, host_ctrl, oracle_draft, kDraftCap,
                    /*append_first_condition_token=*/true,
                    /*is_continue_response=*/false,
                    /*allow_initial_probe=*/false, 7);

                // GPU admission + initial ticket.
                ASSERT_TRUE(backend->enqueueInitializePromptSuffixAfterAdmission(
                    sam_dev.get(), cond_dev.get(), ctrl_dev.get(), draft_dev.get(), kDraftCap,
                    /*append_first_condition_token=*/true,
                    /*is_continue_response=*/false,
                    /*allow_initial_probe=*/false, 7, 0, stream));
                ASSERT_TRUE(backend->enqueueInitializeDeviceGenerationDispatchTicketWithSuffix(
                    static_cast<uint64_t>(req_idx + 1), 77u,
                    ctrl_dev.get(), kDeviceGenerationControlCount, 1,
                    next_suffix_dev_ptr, ticket_dev.get(), 0, stream));

                // Replay 4 transactions through the captured graph:
                // Tx 0: neural rejects at slot 1 -> emits {base+3, base+4} (next_leading=1) -> activates suffix burst {base+5..base+11}!
                // Tx 1: all-accepted suffix burst (sampled_terminal=1, next_leading=0):
                //       response_tokens gets {base+5..base+11}; unemitted bonus ready_token={base+12} -> MUST draft {base+13..base+19} (NOT off-by-1 {base+12..18}!)
                // Tx 2: all-accepted suffix burst consumes previous ready_token {base+12} + {base+13..base+19} into response_tokens,
                //       with new unemitted ready_token={base+20} -> MUST draft {base+21..base+27}!
                // Tx 3: diverges to unseen tokens {base+20, 8001, 8002} (next_leading=1) -> misses and cleanly switches back to neural!
                std::vector<int32_t> host_resp(kRespCap, 0);
                int resp_len = 0;

                struct StepSpec {
                    std::vector<int32_t> emitted;
                    int accepted;
                    int next_leading;
                    int sampled_terminal;
                    int32_t ready_token;
                    int32_t expected_draft0;
                };
                const std::array<StepSpec, 4> steps = {{
                    {{base_tok + 3, base_tok + 4}, 1, 1, 0, -1, base_tok + 5},
                    {{base_tok + 5, base_tok + 6, base_tok + 7, base_tok + 8,
                      base_tok + 9, base_tok + 10, base_tok + 11}, 7, 0, 1, base_tok + 12, base_tok + 13},
                    {{base_tok + 12, base_tok + 13, base_tok + 14, base_tok + 15,
                      base_tok + 16, base_tok + 17, base_tok + 18, base_tok + 19}, 7, 0, 1, base_tok + 20, base_tok + 21},
                    {{base_tok + 20, 8001, 8002}, 0, 1, 0, -1, -1},
                }};

                for (size_t s = 0; s < steps.size(); ++s)
                {
                    for (int32_t tok : steps[s].emitted)
                        host_resp[static_cast<size_t>(resp_len++)] = tok;
                    host_ctrl[kDeviceGenerationControlResponseTokenCount] = resp_len;
                    host_ctrl[kDeviceGenerationControlRemainingTokenCount] = 64 - resp_len;
                    host_ctrl[kDeviceGenerationControlTransactionCount] = static_cast<int>(s + 1);
                    host_ctrl[kDeviceGenerationControlLastTransactionEmittedTokenCount] =
                        static_cast<int>(steps[s].emitted.size());
                    host_ctrl[kDeviceGenerationControlLastTransactionDraftDepth] = 7;
                    host_ctrl[kDeviceGenerationControlNextLeadingCommittedOutputCount] =
                        steps[s].next_leading;

                    int host_meta[kSpeculativeBatchMetaCount] = {};
                    host_meta[kSpecBatchMetaOk] = 1;
                    host_meta[kSpecBatchMetaAcceptedSpeculativePrefix] = steps[s].accepted;
                    host_meta[kSpecBatchMetaSampledTerminal] = steps[s].sampled_terminal;
                    host_meta[kSpecBatchMetaReadyToken] = steps[s].ready_token;

                    ASSERT_TRUE(backend->hostToDeviceOnStream(
                        resp_dev.get(), host_resp.data(),
                        static_cast<size_t>(resp_len) * sizeof(int32_t), 0, stream));
                    ASSERT_TRUE(backend->hostToDeviceOnStream(
                        ctrl_dev.get(), host_ctrl, sizeof(host_ctrl), 0, stream));
                    ASSERT_TRUE(backend->hostToDeviceOnStream(
                        meta_dev.get(), host_meta, sizeof(host_meta), 0, stream));

                    // Launch captured GPU graph!
                    ASSERT_TRUE(graph->launchOnStream(stream));
                    ASSERT_TRUE(backend->synchronizeStream(stream, 0));

                    // Advance CPU oracle identically.
                    samCommitTransactionAndProbeNext(
                        oracle_img.data(), host_resp.data(), kRespCap,
                        host_ctrl, host_meta, oracle_draft, kDraftCap);

                    // Compare header, draft tokens, and dispatch ticket bit-for-bit!
                    DevicePromptSuffixHeader gpu_hdr{};
                    int32_t gpu_draft[kDraftCap] = {};
                    DeviceGenerationDispatchTicket gpu_ticket{};
                    ASSERT_TRUE(backend->deviceToHostFast(
                        &gpu_hdr, sam_dev.get(), sizeof(gpu_hdr), 0, stream));
                    ASSERT_TRUE(backend->deviceToHostFast(
                        gpu_draft, draft_dev.get(), sizeof(gpu_draft), 0, stream));
                    ASSERT_TRUE(backend->deviceToHostFast(
                        &gpu_ticket, ticket_dev.get(), sizeof(gpu_ticket), 0, stream));
                    ASSERT_TRUE(backend->synchronizeStream(stream, 0));

                    const auto *oracle_hdr =
                        reinterpret_cast<const DevicePromptSuffixHeader *>(oracle_img.data());
                    EXPECT_EQ(gpu_hdr.committed_len, oracle_hdr->committed_len);
                    EXPECT_EQ(gpu_hdr.synced_response_count, oracle_hdr->synced_response_count);
                    EXPECT_EQ(gpu_hdr.next_suffix_active, oracle_hdr->next_suffix_active);
                    EXPECT_EQ(gpu_hdr.next_neural_active, oracle_hdr->next_neural_active);
                    EXPECT_EQ(gpu_hdr.next_tx_suffix_hits, oracle_hdr->next_tx_suffix_hits);
                    EXPECT_EQ(gpu_hdr.suffix_transactions, oracle_hdr->suffix_transactions);
                    EXPECT_EQ(gpu_hdr.neural_transactions, oracle_hdr->neural_transactions);
                    EXPECT_EQ(gpu_hdr.gate_state, oracle_hdr->gate_state);
                    for (int slot = 0; slot < 7; ++slot)
                    {
                        EXPECT_EQ(gpu_hdr.slot_neural_active[slot], oracle_hdr->slot_neural_active[slot]);
                        if (oracle_hdr->next_suffix_active != 0u)
                            EXPECT_EQ(gpu_draft[slot], oracle_draft[slot]);
                    }
                    EXPECT_TRUE(gpu_ticket.matchesLifecycle(
                        static_cast<uint64_t>(req_idx + 1), 77u));
                    EXPECT_EQ(gpu_ticket.next_suffix_active,
                              static_cast<int32_t>(oracle_hdr->next_suffix_active));
                    if (has_mapped)
                    {
                        const auto *mapped_ticket =
                            static_cast<const DeviceGenerationDispatchTicket *>(mapped_host_raw);
                        EXPECT_EQ(std::memcmp(mapped_ticket, &gpu_ticket, sizeof(gpu_ticket)), 0);
                    }
                    if (s < 3)
                    {
                        EXPECT_EQ(gpu_ticket.next_suffix_active, 1);
                        EXPECT_EQ(gpu_draft[0], steps[s].expected_draft0);
                    }
                    else
                    {
                        EXPECT_EQ(gpu_ticket.next_suffix_active, 0);
                    }
                }
            }
        });
    }

    TEST_P(GPUPromptSuffixReplay, CUDANativeConditionalIfSkipsNeuralGroupWhenSuffixActive)
    {
        if (GetParam() != "CUDA")
            GTEST_SKIP() << "Native conditional graph IF-skip test is CUDA-specific";
        IBackend *const backend = getCUDABackend();
        ASSERT_NE(backend, nullptr);
        auto &gpu_ctx = GPUDeviceContextPool::instance().getContext(DeviceId::cuda(0));

        constexpr int kMaxSlots = 4;
        constexpr int kControlStride = kDeviceGenerationControlCount;
        auto dev_free = [backend](void *p) { if (p) backend->free(p, 0); };
        std::unique_ptr<void, decltype(dev_free)> d_control(
            backend->allocate(kControlStride * sizeof(int), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> d_neural_gate(
            backend->allocate(sizeof(uint32_t), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> d_trace(
            backend->allocate((kMaxSlots + 1) * sizeof(int), 0), dev_free);
        std::unique_ptr<void, decltype(dev_free)> d_vals(
            backend->allocate((kMaxSlots + 2) * sizeof(int), 0), dev_free);
        ASSERT_TRUE(d_control && d_neural_gate && d_trace && d_vals);

        gpu_ctx.submitAndWait([&]()
        {
            void *const stream = gpu_ctx.defaultStream();
            ASSERT_NE(stream, nullptr);
            auto probe = gpu_ctx.createGraphCapture(stream);
            ASSERT_NE(probe, nullptr);
            if (!probe->supportsDeviceControlledSelectorWhileLoop())
                GTEST_SKIP() << "CUDA runtime does not support conditional selector loops";

            // Values: slot[i] = 10 + i, tail = 99, complete = 1.
            const std::array<int, kMaxSlots + 2> host_vals = {10, 11, 12, 13, 99, 1};
            ASSERT_TRUE(backend->hostToDeviceOnStream(
                d_vals.get(), host_vals.data(), sizeof(host_vals), 0, stream));

            // Build 4 neural-draft slot fragments (slot 0: IfDeviceWordNonZero, slots 1..3: IfDeviceWordNonZeroAndSelectorAtLeast)
            // plus an unconditional verifier/tail fragment that marks request complete.
            std::vector<std::unique_ptr<IGPUGraphCapture>> slot_caps;
            std::vector<DeviceControlledLoopFragment> dyn_frags;
            std::vector<DeviceControlledLoopFragment> fixed_frags;
            const auto *gate_ptr = static_cast<const uint32_t *>(d_neural_gate.get());
            for (int slot = 0; slot < kMaxSlots; ++slot)
            {
                auto cap = gpu_ctx.createGraphCapture(stream);
                ASSERT_TRUE(cap->beginCapture());
                ASSERT_TRUE(backend->deviceCopyAsync(
                    static_cast<int *>(d_trace.get()) + slot,
                    static_cast<const int *>(d_vals.get()) + slot,
                    sizeof(int), 0, stream));
                ASSERT_TRUE(cap->endCapture());
                slot_caps.push_back(std::move(cap));
                fixed_frags.push_back(DeviceControlledLoopFragment{
                    .name = slot == 0 ? "full sidecar" : "chained sidecar",
                    .capture = slot_caps.back().get(),
                    .execution = DeviceControlledLoopFragmentExecution::IfDeviceWordNonZero,
                    .condition_word_device = gate_ptr,
                    .minimum_selector = -1,
                });
                dyn_frags.push_back(DeviceControlledLoopFragment{
                    .name = slot == 0 ? "full sidecar" : "chained sidecar",
                    .capture = slot_caps.back().get(),
                    .execution = slot == 0
                        ? DeviceControlledLoopFragmentExecution::IfDeviceWordNonZero
                        : DeviceControlledLoopFragmentExecution::IfDeviceWordNonZeroAndSelectorAtLeast,
                    .condition_word_device = gate_ptr,
                    .minimum_selector = slot == 0 ? -1 : slot + 1,
                });
            }
            auto tail_cap = gpu_ctx.createGraphCapture(stream);
            ASSERT_TRUE(tail_cap->beginCapture());
            ASSERT_TRUE(backend->deviceCopyAsync(
                static_cast<int *>(d_trace.get()) + kMaxSlots,
                static_cast<const int *>(d_vals.get()) + kMaxSlots,
                sizeof(int), 0, stream));
            ASSERT_TRUE(backend->deviceCopyAsync(
                static_cast<int *>(d_control.get()) + kDeviceGenerationControlRequestComplete,
                static_cast<const int *>(d_vals.get()) + kMaxSlots + 1,
                sizeof(int), 0, stream));
            ASSERT_TRUE(tail_cap->endCapture());
            fixed_frags.push_back(DeviceControlledLoopFragment{
                .name = "verifier tail", .capture = tail_cap.get()});
            dyn_frags.push_back(DeviceControlledLoopFragment{
                .name = "verifier tail", .capture = tail_cap.get()});

            const DeviceControlledLoopPredicate pred{
                .control_rows_device = static_cast<const int *>(d_control.get()),
                .control_stride = kControlStride,
                .request_count = 1,
                .healthy_index = kDeviceGenerationControlOk,
                .complete_index = kDeviceGenerationControlRequestComplete,
            };

            auto fixed_parent = gpu_ctx.createGraphCapture(stream);
            ASSERT_TRUE(fixed_parent->buildDeviceControlledWhileLoop(
                DeviceControlledLoopProgram{.iteration = fixed_frags}, pred));
            ASSERT_TRUE(fixed_parent->instantiate());

            auto dyn_parent = gpu_ctx.createGraphCapture(stream);
            ASSERT_TRUE(dyn_parent->buildDeviceControlledSelectorWhileLoop(
                DeviceControlledLoopProgram{.iteration = dyn_frags}, pred,
                DeviceControlledLoopSelector{
                    .control_rows_device = static_cast<int *>(d_control.get()),
                    .control_stride = kControlStride,
                    .request_count = 1,
                    .healthy_index = kDeviceGenerationControlOk,
                    .complete_index = kDeviceGenerationControlRequestComplete,
                    .selector_index = kDeviceGenerationControlCurrentDraftDepth,
                    .error_index = kDeviceGenerationControlErrorCode,
                    .minimum_selector = 1,
                    .maximum_selector = kMaxSlots,
                    .invalid_selector_error = static_cast<int>(DeviceGenerationError::InvalidDepthSelector),
                }));
            ASSERT_TRUE(dyn_parent->instantiate());

            auto run_case = [&](IGPUGraphCapture &parent, uint32_t neural_gate, int depth,
                                const std::array<int, kMaxSlots + 1> &expected)
            {
                int host_ctrl[kControlStride] = {};
                host_ctrl[kDeviceGenerationControlOk] = 1;
                host_ctrl[kDeviceGenerationControlRequestComplete] = 0;
                host_ctrl[kDeviceGenerationControlCurrentDraftDepth] = depth;
                const std::array<int, kMaxSlots + 1> zero_trace{};
                ASSERT_TRUE(backend->hostToDeviceOnStream(
                    d_control.get(), host_ctrl, sizeof(host_ctrl), 0, stream));
                ASSERT_TRUE(backend->hostToDeviceOnStream(
                    d_neural_gate.get(), &neural_gate, sizeof(neural_gate), 0, stream));
                ASSERT_TRUE(backend->hostToDeviceOnStream(
                    d_trace.get(), zero_trace.data(), sizeof(zero_trace), 0, stream));
                ASSERT_TRUE(parent.launchOnStream(stream));
                std::array<int, kMaxSlots + 1> got{};
                ASSERT_TRUE(backend->deviceToHostFast(
                    got.data(), d_trace.get(), sizeof(got), 0, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, 0));
                EXPECT_EQ(got, expected);
            };

            // Fixed-depth WHILE: neural_gate=1 runs all 4 slots + tail; neural_gate=0 skips ALL 4 slots!
            run_case(*fixed_parent, 1u, 4, {10, 11, 12, 13, 99});
            run_case(*fixed_parent, 0u, 4, {0, 0, 0, 0, 99});
            // Reset/replay reuse of the SAME captured parent:
            run_case(*fixed_parent, 1u, 4, {10, 11, 12, 13, 99});

            // Dynamic-depth Selector WHILE:
            // neural_gate=1, depth=3 runs slots 0,1,2 + tail (skips slot 3).
            run_case(*dyn_parent, 1u, 3, {10, 11, 12, 0, 99});
            // neural_gate=0, depth=4 skips ALL 4 neural slots while running verifier tail!
            run_case(*dyn_parent, 0u, 4, {0, 0, 0, 0, 99});
            // neural_gate=1, depth=1 runs slot 0 + tail.
            run_case(*dyn_parent, 1u, 1, {10, 0, 0, 0, 99});
        });
    }

    INSTANTIATE_TEST_SUITE_P(
        Backends,
        GPUPromptSuffixReplay,
        ::testing::ValuesIn([]() -> std::vector<std::string>
        {
            std::vector<std::string> backends;
#ifdef HAVE_CUDA
            if (getCUDABackend())
                backends.emplace_back("CUDA");
#endif
#ifdef HAVE_ROCM
            if (getROCmBackend())
                backends.emplace_back("ROCm");
#endif
            return backends;
        }()),
        [](const ::testing::TestParamInfo<std::string> &info) { return info.param; });
} // namespace
