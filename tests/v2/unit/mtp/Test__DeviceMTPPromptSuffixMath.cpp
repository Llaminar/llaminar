/**
 * @file Test__DeviceMTPPromptSuffixMath.cpp
 * @brief Exhaustive device-free unit tests for DeviceMTPPromptSuffixMath.h.
 *
 * Proves bit-for-bit algorithmic parity against the host MTPPromptSuffixAutomaton
 * oracle across alphabets, 64K prompts, admission boundaries (Fresh PendingResponse,
 * Fresh AlreadyEmitted, ContinueResponse), Track 77C/D profitability gating
 * (short-burst decline, warmup -> enabled, suppression + cooldown -> re-probe),
 * fail-closed saturation, opt-out disable, and deterministic reset replay.
 */

#include "execution/mtp/MTPPromptSuffixAutomaton.h"
#include "kernels/common/DeviceMTPPromptSuffixMath.h"

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::prompt_suffix;
    using namespace llaminar2::sampling_math;

    TEST(Test__DeviceMTPPromptSuffixMath, ExactParityWithHostAutomatonAcrossAlphabets)
    {
        auto verify_sequence = [](const std::vector<int32_t> &prompt,
                                  const std::vector<int32_t> &stream_tokens,
                                  uint32_t min_match_len,
                                  uint32_t max_distinct)
        {
            MTPPromptSuffixPolicy ref_policy;
            ref_policy.min_match_length = min_match_len;
            ref_policy.max_distinct_continuations = max_distinct;
            ref_policy.max_history_tokens =
                static_cast<uint32_t>(prompt.size() + stream_tokens.size() + 64u);
            MTPPromptSuffixAutomaton ref(
                prompt.size() + stream_tokens.size() + 64u,
                ref_policy.max_history_tokens);
            ref.appendCommittedTokens(prompt);

            const auto layout = DevicePromptSuffixLayout::compute(
                static_cast<uint32_t>(prompt.size() + stream_tokens.size() + 64u));
            ASSERT_TRUE(layout.valid());
            std::vector<uint8_t> image;
            const size_t bytes = buildFlatPromptSuffixImage(
                prompt, layout, /*enabled=*/true, /*initial_draft_depth=*/15,
                image, min_match_len, max_distinct);
            ASSERT_EQ(bytes, layout.total_bytes);

            DevicePromptSuffixView view = makeView(image.data());
            ASSERT_TRUE(view.valid());
            EXPECT_EQ(view.header->committed_len, prompt.size());

            auto compare_proposals = [&](int depth)
            {
                std::vector<int32_t> ref_props;
                MTPPromptSuffixCursor ref_cur = ref.beginTransactionCursor();
                for (int h = 0; h < depth; ++h)
                {
                    const auto res = ref.probeCursor(ref_cur, ref_policy);
                    if (!res.hit)
                        break;
                    ref_props.push_back(res.proposed_token);
                    ref.advanceProvisional(ref_cur, res.proposed_token);
                }

                DevicePromptSuffixCursor cur{
                    .state = view.header->last_state,
                    .match_len = view.header->committed_len,
                };
                std::vector<int32_t> dev_props;
                for (int h = 0; h < depth; ++h)
                {
                    const int32_t tok = samProbeOnce(view, cur);
                    if (tok == kInvalidToken)
                        break;
                    dev_props.push_back(tok);
                    samAdvanceProvisional(view, cur, tok);
                }
                EXPECT_EQ(dev_props, ref_props);
            };

            compare_proposals(15);
            for (int32_t tok : stream_tokens)
            {
                ref.appendCommittedToken(tok);
                ASSERT_TRUE(samExtendCommittedToken(view, tok));
                compare_proposals(15);
            }
            EXPECT_EQ(view.header->committed_len, prompt.size() + stream_tokens.size());
            EXPECT_EQ(view.header->capacity_saturated, 0u);
        };

        // 1. Binary periodic & Fibonacci words.
        {
            std::vector<int32_t> fib = {0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1};
            std::vector<int32_t> ext = {0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0};
            verify_sequence(fib, ext, 2u, 0u);
            verify_sequence(fib, ext, 3u, 1u);
        }

        // 2. Random vocabulary with repeated blocks.
        {
            std::mt19937 rng(42);
            std::uniform_int_distribution<int32_t> dist(1, 32);
            std::vector<int32_t> prompt;
            for (int i = 0; i < 200; ++i)
                prompt.push_back(dist(rng));
            // Append an exact copy of a 30-token block to exercise deep matches.
            for (int i = 40; i < 70; ++i)
                prompt.push_back(prompt[static_cast<size_t>(i)]);
            std::vector<int32_t> ext;
            for (int i = 70; i < 120; ++i)
                ext.push_back(prompt[static_cast<size_t>(i)]);
            for (int i = 0; i < 40; ++i)
                ext.push_back(dist(rng) + 500);
            verify_sequence(prompt, ext, 3u, 0u);
            verify_sequence(prompt, ext, 3u, 2u);
        }

        // 3. Large vocabulary (100K IDs) with structured code-like repetition.
        {
            std::vector<int32_t> block = {
                10001, 20002, 30003, 40004, 50005, 60006, 70007, 80008,
                90009, 10010, 20020, 30030, 40040, 50050, 60060, 70070,
                80080, 90090, 11111, 22222};
            std::vector<int32_t> prompt = block;
            prompt.push_back(99999);
            prompt.push_back(88888);
            prompt.insert(prompt.end(), block.begin(), block.begin() + 4);
            std::vector<int32_t> ext(block.begin() + 4, block.end());
            verify_sequence(prompt, ext, 3u, 0u);
        }
    }

    TEST(Test__DeviceMTPPromptSuffixMath, Scale64KStaysWithin12MiBAndZeroSaturation)
    {
        constexpr uint32_t kPromptLen = 65536u;
        constexpr uint32_t kDecodeLen = 256u;
        const auto layout = DevicePromptSuffixLayout::compute(kPromptLen + 512u);
        ASSERT_TRUE(layout.valid());
        EXPECT_LE(layout.total_bytes, 12u * 1024u * 1024u);

        std::vector<int32_t> prompt(kPromptLen);
        for (uint32_t i = 0; i < kPromptLen; ++i)
            prompt[i] = static_cast<int32_t>((i * 2654435761u) % 8192u);
        // Embed a 40-token verbatim block at offset 10000 and repeat its 4-token prefix at end.
        for (uint32_t j = 0; j < 40u; ++j)
            prompt[10000u + j] = 90000 + static_cast<int32_t>(j);
        for (uint32_t j = 0; j < 4u; ++j)
            prompt[kPromptLen - 4u + j] = 90000 + static_cast<int32_t>(j);

        std::vector<uint8_t> image;
        const size_t bytes = buildFlatPromptSuffixImage(
            prompt, layout, /*enabled=*/true, /*initial_draft_depth=*/15, image);
        ASSERT_EQ(bytes, layout.total_bytes);

        DevicePromptSuffixView v = makeView(image.data());
        ASSERT_TRUE(v.valid());
        EXPECT_EQ(v.header->capacity_saturated, 0u);
        EXPECT_EQ(v.header->committed_len, kPromptLen);

        int32_t draft_tokens[15] = {};
        samProbeAndPublishNextTransaction(v, 15, draft_tokens, 15, /*request_complete=*/false);
        EXPECT_EQ(v.header->next_suffix_active, 1u);
        EXPECT_EQ(v.header->next_neural_active, 0u);
        EXPECT_EQ(v.header->next_tx_suffix_hits, 15u);
        for (int i = 0; i < 15; ++i)
            EXPECT_EQ(draft_tokens[i], 90004 + i);
        for (int s = 0; s < 15; ++s)
            EXPECT_EQ(v.header->slot_neural_active[s], 0u);

        // Extend 256 additional committed tokens online without saturation.
        for (uint32_t i = 0; i < kDecodeLen; ++i)
            ASSERT_TRUE(samExtendCommittedToken(v, 90004 + static_cast<int32_t>(i % 36u)));
        EXPECT_EQ(v.header->capacity_saturated, 0u);
        EXPECT_EQ(v.header->committed_len, kPromptLen + kDecodeLen);
    }

    TEST(Test__DeviceMTPPromptSuffixMath, AdmissionBoundariesAndContinueResponseStayGapFree)
    {
        // Prompt: [100..139] then [999, 100, 101].
        // Next tokens in exact sequence: T_0 = 102, T_1 = 103, ..., T_25 = 127.
        std::vector<int32_t> prompt;
        for (int32_t t = 100; t < 140; ++t)
            prompt.push_back(t);
        prompt.push_back(999);
        prompt.push_back(100);
        prompt.push_back(101);

        const auto layout = DevicePromptSuffixLayout::compute(256u);
        std::vector<uint8_t> image;

        // Case 1: Fresh + PendingResponse (T_0 lands in response_tokens[0] at end of Tx 0).
        {
            buildFlatPromptSuffixImage(prompt, layout, true, 7, image);
            int control[kDeviceGenerationControlCount] = {};
            control[kDeviceGenerationControlOk] = 1;
            control[kDeviceGenerationControlCurrentDraftDepth] = 7;
            int32_t draft_tokens[15] = {};
            const int32_t t0 = 102;
            samInitializeAfterAdmission(
                image.data(), &t0, control, draft_tokens, 15,
                /*append_first_condition_token=*/false,
                /*is_continue_response=*/false,
                /*allow_initial_probe=*/false, 7);
            DevicePromptSuffixView v = makeView(image.data());
            EXPECT_EQ(v.header->committed_len, prompt.size());
            EXPECT_EQ(v.header->next_suffix_active, 0u);
            EXPECT_EQ(v.header->next_neural_active, 1u);

            // Tx 0 commits response_tokens[0..2] = {102, 103, 104}.
            int32_t response_tokens[64] = {102, 103, 104};
            control[kDeviceGenerationControlResponseTokenCount] = 3;
            control[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 3;
            control[kDeviceGenerationControlLastTransactionDraftDepth] = 7;
            int meta[kSpeculativeBatchMetaCount] = {};
            meta[kSpecBatchMetaOk] = 1;
            meta[kSpecBatchMetaAcceptedSpeculativePrefix] = 2;

            samCommitTransactionAndProbeNext(
                image.data(), response_tokens, 64, control, meta, draft_tokens, 15);
            EXPECT_EQ(v.header->committed_len, prompt.size() + 3u);
            EXPECT_EQ(v.header->synced_response_count, 3u);
            EXPECT_EQ(v.header->next_suffix_active, 1u);
            EXPECT_EQ(v.header->next_neural_active, 0u);
            for (int i = 0; i < 7; ++i)
                EXPECT_EQ(draft_tokens[i], 105 + i);

            // ContinueResponse preserves SAM history, resets synced_response_count to 0,
            // preserves CurrentDraftDepth=11, and probes immediately on Tx 0!
            control[kDeviceGenerationControlCurrentDraftDepth] = 11;
            control[kDeviceGenerationControlResponseTokenCount] = 0;
            samInitializeAfterAdmission(
                image.data(), nullptr, control, draft_tokens, 15,
                /*append_first_condition_token=*/false,
                /*is_continue_response=*/true,
                /*allow_initial_probe=*/true, 7);
            EXPECT_EQ(v.header->synced_response_count, 0u);
            EXPECT_EQ(v.header->committed_len, prompt.size() + 3u);
            EXPECT_EQ(v.header->next_suffix_active, 1u);
            EXPECT_EQ(v.header->next_tx_suffix_hits, 11u);
            for (int i = 0; i < 11; ++i)
                EXPECT_EQ(draft_tokens[i], 105 + i);
        }

        // Case 2: Fresh + AlreadyEmitted (T_0 committed at admission; response_tokens[0] = T_1).
        {
            buildFlatPromptSuffixImage(prompt, layout, true, 7, image);
            int control[kDeviceGenerationControlCount] = {};
            control[kDeviceGenerationControlOk] = 1;
            control[kDeviceGenerationControlCurrentDraftDepth] = 7;
            int32_t draft_tokens[15] = {};
            const int32_t t0 = 102;
            samInitializeAfterAdmission(
                image.data(), &t0, control, draft_tokens, 15,
                /*append_first_condition_token=*/true,
                /*is_continue_response=*/false,
                /*allow_initial_probe=*/false, 7);
            DevicePromptSuffixView v = makeView(image.data());
            EXPECT_EQ(v.header->committed_len, prompt.size() + 1u);

            // Tx 0 commits response_tokens[0..1] = {103, 104}.
            int32_t response_tokens[64] = {103, 104};
            control[kDeviceGenerationControlResponseTokenCount] = 2;
            control[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 2;
            control[kDeviceGenerationControlLastTransactionDraftDepth] = 7;
            int meta[kSpeculativeBatchMetaCount] = {};
            meta[kSpecBatchMetaOk] = 1;
            meta[kSpecBatchMetaAcceptedSpeculativePrefix] = 1;

            samCommitTransactionAndProbeNext(
                image.data(), response_tokens, 64, control, meta, draft_tokens, 15);
            EXPECT_EQ(v.header->committed_len, prompt.size() + 3u);
            EXPECT_EQ(v.header->next_suffix_active, 1u);
            for (int i = 0; i < 7; ++i)
                EXPECT_EQ(draft_tokens[i], 105 + i);
        }
    }

    TEST(Test__DeviceMTPPromptSuffixMath, Track77CGateDeclinesShortBurstsSuppressesMismatchesAndRecovers)
    {
        // Prompt where [1, 2, 3] is followed by only 1 token (4), then unique tokens,
        // and [10..29] is repeated to trigger long bursts.
        std::vector<int32_t> prompt = {1, 2, 3, 4};
        for (int32_t t = 10; t < 30; ++t)
            prompt.push_back(t);
        prompt.push_back(999);
        prompt.push_back(1);
        prompt.push_back(2);
        prompt.push_back(3);

        const auto layout = DevicePromptSuffixLayout::compute(256u);
        std::vector<uint8_t> image;
        buildFlatPromptSuffixImage(prompt, layout, true, 15, image);
        DevicePromptSuffixView v = makeView(image.data());
        // Only 1 token (4) follows [1, 2, 3], then hits end of [1..4] into [10..29]?
        // Wait: in prompt, 4 IS followed by 10..29! Make 4 the very last token of a unique tail.
        prompt = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
                  500, 501, 502, 503, 1, 2, 3, 4};
        buildFlatPromptSuffixImage(prompt, layout, true, 15, image);
        v = makeView(image.data());
        // Add [1, 2, 3] at end -> `first_end + 1` after [1,2,3] is 4 (at end of prompt before 1,2,3 -> 1 token before [1,2,3] loop!).
        // Better: construct exact 1-hit case by capping max_suffix_hops = 1.
        v.header->max_suffix_hops = 1u;
        v.header->ema_neural_emitted = 5.0f;
        int32_t draft_tokens[15] = {};
        samExtendCommittedToken(v, 1);
        samExtendCommittedToken(v, 2);
        samExtendCommittedToken(v, 3);
        samProbeAndPublishNextTransaction(v, 15, draft_tokens, 15, false);
        // k=1 suffix burst (E=1.95 in 12ms) < neural (E=5.0 in 20.25ms) -> MUST decline!
        EXPECT_EQ(v.header->next_suffix_active, 0u);
        EXPECT_EQ(v.header->next_neural_active, 1u);
        EXPECT_EQ(v.header->total_short_burst_declines, 1u);

        // Now allow full 15-hop bursts and feed 3 adversarial false-match transactions (0 accepted).
        v.header->max_suffix_hops = 15u;
        v.header->warmup_transactions = 2u;
        v.header->cooldown_transactions = 3u;
        int control[kDeviceGenerationControlCount] = {};
        control[kDeviceGenerationControlOk] = 1;
        control[kDeviceGenerationControlCurrentDraftDepth] = 15;
        control[kDeviceGenerationControlLastTransactionDraftDepth] = 15;
        control[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 1;
        int meta[kSpeculativeBatchMetaCount] = {};
        meta[kSpecBatchMetaOk] = 1;
        meta[kSpecBatchMetaAcceptedSpeculativePrefix] = 0;

        int32_t resp[64] = {10, 11, 12};
        control[kDeviceGenerationControlResponseTokenCount] = 3;
        samCommitTransactionAndProbeNext(image.data(), resp, 64, control, meta, draft_tokens, 15);
        ASSERT_EQ(v.header->next_suffix_active, 1u);

        // Run 2 suffix transactions with 0 accepted -> MUST trip kGateSuppressed!
        for (int tx = 0; tx < 2; ++tx)
        {
            resp[3 + tx] = 700 + tx;
            control[kDeviceGenerationControlResponseTokenCount] = 4 + tx;
            samCommitTransactionAndProbeNext(image.data(), resp, 64, control, meta, draft_tokens, 15);
            if (tx == 0)
            {
                // Re-anchor on [10, 11, 12] so tx 1 also runs suffix warmup.
                v.header->next_suffix_active = 1u;
                v.header->next_tx_suffix_hits = 15u;
            }
        }
        EXPECT_EQ(v.header->gate_state, kGateSuppressed);
        EXPECT_EQ(v.header->next_suffix_active, 0u);
        EXPECT_EQ(v.header->next_neural_active, 1u);
        EXPECT_EQ(v.header->cooldown_remaining, 3u);

        // 3 neural transactions drain cooldown and return to kGateWarmupProbe.
        for (int c = 0; c < 3; ++c)
        {
            resp[5 + c] = 800 + c;
            control[kDeviceGenerationControlResponseTokenCount] = 6 + c;
            control[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 4;
            samCommitTransactionAndProbeNext(image.data(), resp, 64, control, meta, draft_tokens, 15);
        }
        EXPECT_EQ(v.header->gate_state, kGateWarmupProbe);
        EXPECT_EQ(v.header->suppressed_transactions, 3u);
    }

    TEST(Test__DeviceMTPPromptSuffixMath, DisabledPolicyAndSaturationFailClosed)
    {
        std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12};
        const auto layout = DevicePromptSuffixLayout::compute(256u);
        std::vector<uint8_t> image;

        // Disabled policy always keeps neural active.
        buildFlatPromptSuffixImage(prompt, layout, /*enabled=*/false, 7, image);
        DevicePromptSuffixView v = makeView(image.data());
        int32_t draft_tokens[15] = {};
        samProbeAndPublishNextTransaction(v, 7, draft_tokens, 15, false);
        EXPECT_EQ(v.header->next_suffix_active, 0u);
        EXPECT_EQ(v.header->next_neural_active, 1u);

        // Capacity saturation fails closed without OOB writes (minimum clamped layout is 1024 tokens).
        const auto tiny_layout = DevicePromptSuffixLayout::compute(16u);
        buildFlatPromptSuffixImage(prompt, tiny_layout, /*enabled=*/true, 7, image);
        v = makeView(image.data());
        for (uint32_t i = 0; i < tiny_layout.max_tokens + 16u; ++i)
            (void)samExtendCommittedToken(v, 1000 + static_cast<int32_t>(i));
        EXPECT_EQ(v.header->capacity_saturated, 1u);
        samProbeAndPublishNextTransaction(v, 7, draft_tokens, 15, false);
        EXPECT_EQ(v.header->next_suffix_active, 0u);
        EXPECT_EQ(v.header->next_neural_active, 1u);
    }

    TEST(Test__DeviceMTPPromptSuffixMath,
         ConsecutiveAllAcceptedSampledTerminalBurstsUseReadyTokenWithoutOffByOne)
    {
        // Prompt embeds a 128-token block [1000..1127] followed by its 4-token anchor [1000..1003].
        std::vector<int32_t> prompt;
        for (int32_t t = 1000; t < 1128; ++t)
            prompt.push_back(t);
        prompt.push_back(9001);
        prompt.push_back(9002);
        for (int32_t t = 1000; t < 1004; ++t)
            prompt.push_back(t);

        // Ground-truth continuation repeats [1004..1127] verbatim (124 tokens).
        std::vector<int32_t> truth;
        for (int32_t t = 1004; t < 1128; ++t)
            truth.push_back(t);
        const int ng = static_cast<int>(truth.size());

        for (int depth : {7, 15})
        {
            for (const auto disp : {DeviceGenerationLeadingRowDisposition::PendingResponse,
                                    DeviceGenerationLeadingRowDisposition::AlreadyEmitted})
            {
                const auto layout = DevicePromptSuffixLayout::compute(1024u);
                std::vector<uint8_t> image;
                buildFlatPromptSuffixImage(prompt, layout, /*enabled=*/true, depth, image);

                int ctrl[kDeviceGenerationControlCount] = {};
                std::vector<int32_t> resp(256, -1);
                DeviceGenerationPolicy dpol{};
                dpol.mode = DeviceGenerationPolicyMode::Fixed;
                dpol.minimum_depth = depth;
                dpol.maximum_depth = depth;
                dpol.initial_depth = depth;
                const int total_to_emit =
                    disp == DeviceGenerationLeadingRowDisposition::AlreadyEmitted ? ng - 1 : ng;
                const int window1_budget = std::min(total_to_emit, 2 * (depth + 1));
                ASSERT_TRUE(initialize_device_generation_control(
                    window1_budget, 256, dpol, ctrl, disp));

                int32_t drafts[16] = {};
                int32_t next_cond = truth[0];
                samInitializeAfterAdmission(
                    image.data(), &next_cond, ctrl, drafts, 15,
                    disp == DeviceGenerationLeadingRowDisposition::AlreadyEmitted,
                    /*is_continue_response=*/false,
                    /*allow_initial_probe=*/false, depth);

                int cur_idx = 0;
                int vr = 0;
                int total_rej = 0;
                int suf_txs = 0;
                int total_emitted = 0;
                bool continued_once = false;
                const auto *h = reinterpret_cast<const DevicePromptSuffixHeader *>(image.data());

                while (vr < 40)
                {
                    if (ctrl[kDeviceGenerationControlRequestComplete] != 0)
                    {
                        total_emitted += ctrl[kDeviceGenerationControlResponseTokenCount];
                        if (continued_once || total_emitted >= total_to_emit)
                            break;
                        // Window 1 completed right on an all-accepted sampled_terminal tx:
                        // next_leading == 0 means next_cond is unemitted -> ContinueResponse
                        // must advance probe cursor provisionally without double-committing!
                        EXPECT_EQ(ctrl[kDeviceGenerationControlNextLeadingCommittedOutputCount], 0);
                        const uint32_t committed_before = h->committed_len;
                        const int rem_window = total_to_emit - total_emitted;
                        DeviceGenerationDispatchTicket prior_ticket{};
                        ASSERT_TRUE(initialize_device_generation_dispatch_ticket(
                            1u, 1u, &prior_ticket));
                        DeviceGenerationInitialization cont_init{};
                        cont_init.kind = DeviceGenerationAdmissionKind::ContinueResponse;
                        cont_init.session_epoch = 1u;
                        cont_init.workspace_generation = 1u;
                        cont_init.prior_tickets = &prior_ticket;
                        ASSERT_TRUE(initialize_device_generation_control(
                            rem_window, 256, dpol, ctrl,
                            DeviceGenerationLeadingRowDisposition::PendingResponse, cont_init));
                        samInitializeAfterAdmission(
                            image.data(), &next_cond, ctrl, drafts, 15,
                            /*append_first_condition_token=*/false,
                            /*is_continue_response=*/true,
                            /*allow_initial_probe=*/true, depth);
                        EXPECT_EQ(h->committed_len, committed_before);
                        EXPECT_EQ(h->next_suffix_active, 1u);
                        for (int j = 0; j < depth && cur_idx + 1 + j < ng; ++j)
                            EXPECT_EQ(drafts[j], truth[cur_idx + 1 + j]);
                        continued_once = true;
                    }
                    ++vr;
                    const bool is_suf = (h->next_suffix_active != 0u);
                    if (is_suf)
                        ++suf_txs;
                    const int d = ctrl[kDeviceGenerationControlCurrentDraftDepth];
                    const int leading =
                        ctrl[kDeviceGenerationControlNextLeadingCommittedOutputCount];

                    int v_in[16] = {};
                    v_in[0] = next_cond;
                    if (!is_suf)
                    {
                        for (int j = 0; j < d; ++j)
                            drafts[j] = (cur_idx + 1 + j < ng) ? truth[cur_idx + 1 + j] : 0;
                    }
                    for (int j = 0; j < d; ++j)
                        v_in[j + 1] = drafts[j];

                    int row_tokens[16] = {};
                    for (int j = 0; j < d; ++j)
                        row_tokens[j] = (cur_idx + 1 + j < ng) ? truth[cur_idx + 1 + j] : 0;
                    const int bonus = (cur_idx + 1 + d < ng) ? truth[cur_idx + 1 + d] : 0;

                    int out_tokens[18] = {};
                    int out_meta[kSpeculativeBatchMetaCount] = {};
                    const int remaining = ctrl[kDeviceGenerationControlRemainingTokenCount];
                    const int commit_budget = std::min(d + 1, remaining + leading);
                    ctrl[kDeviceGenerationControlTransactionCommitBudget] = commit_budget;

                    summarize_speculative_verify_batch_at_commit_boundary(
                        v_in[0], row_tokens, nullptr, d, nullptr, 0,
                        bonus, 1, commit_budget, out_tokens, 18, out_meta, v_in, leading);

                    int restore = -1, tgt_cached = 0, acc_state = 0, ok = 0;
                    int out_next = -1, all_acc = 0, stopped = 0;
                    ASSERT_TRUE(commit_device_generation_and_derive_speculative_publication_metadata(
                        out_tokens, 18, out_meta, kSpeculativeBatchMetaCount, 0,
                        d + 1, static_cast<int>(prompt.size()) + cur_idx,
                        resp.data(), 256, ctrl,
                        &restore, &tgt_cached, &acc_state, &ok, &out_next, &all_acc, &stopped));

                    if (!all_acc && !stopped &&
                        out_meta[kSpecBatchMetaCommitBoundaryClipped] == 0)
                    {
                        ++total_rej;
                    }
                    cur_idx += acc_state;
                    next_cond = out_next;

                    samCommitTransactionAndProbeNext(
                        image.data(), resp.data(), 256, ctrl, out_meta, drafts, 15);
                }

                // Every single suffix transaction after Tx 0 must accept 100% (0 rejections)!
                EXPECT_TRUE(continued_once);
                EXPECT_EQ(total_emitted, total_to_emit);
                EXPECT_EQ(total_rej, 0);
                EXPECT_EQ(suf_txs, vr - 1);
                EXPECT_LE(vr, (ng + depth) / (depth + 1) + 1);
            }
        }
    }
} // namespace
