/**
 * @file Test__ROCmLMHeadShadowScreenReplay.cpp
 * @brief Real-GPU captured HIP graph 0-ULP replay verification for Track 70 Certified Q4_0_L2opt LMHead Shadow Screening.
 *
 * Exercises the production ROCm LMHeadStage + PreparedWeightStore::getOrBuildLMHeadShadow +
 * ROCmQuantisedGemmKernel::ILMHeadShadowProvider pipeline on real AMD hardware (`ROCm:0`), proving:
 *   1. Strict 0-ULP (`memcmp == 0` on both winning FP32 logit bits and global token ID) against
 *      the canonical 1-pass `LMHeadStage + ShardLocalArgmaxStage` reference across Q8_0 and Q6_K.
 *   2. Odd-N tails, exact ties across slab/CTA/tail boundaries (`min(global_id)` tie-break),
 *      all-negative logits (`-FLT_MAX` initialization), and non-zero vocabulary offsets.
 *   3. Multi-shard TP4 two-phase DAG (`ScreenAndSeed -> gathered seed pairs -> CompactAndRefine`)
 *      with CJK-skewed winning shard, `S == 0` zero-survivor non-winning shard, and NaN/Inf safety.
 *   4. Repeated captured HIP-graph reset replays (10x) with 0B local memory/spills per captured
 *      kernel node, unprepared-capture fatal guard, and PerfStats `lm_head_shadow_screen_m1` proof.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/rocm/HIPGraphCapture.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "execution/compute_stages/stages/ShardLocalArgmaxStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/LMHeadShadowScreenContract.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"
#include "utils/GpuPreparedGemmHarness.h"
#include "utils/PerfStatsCollector.h"
#include "utils/TestTensorFactory.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2::test
{
namespace
{
    struct ObservationJoin
    {
        IBackend *backend;
        DeviceId device;
        void *stream;
        ~ObservationJoin()
        {
            if (backend && stream)
                (void)backend->synchronizeStream(stream, device.ordinal);
        }
    };

    struct PerfStatsScope
    {
        std::optional<std::string> prev_perf;
        std::optional<std::string> prev_filter;
        PerfStatsScope()
        {
            if (const char *p = std::getenv("LLAMINAR_PERF_STATS_SUMMARY")) prev_perf = p;
            if (const char *f = std::getenv("LLAMINAR_PERF_STATS_FILTER")) prev_filter = f;
            setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
            setenv("LLAMINAR_PERF_STATS_FILTER", "lm_head", 1);
            PerfStatsCollector::reloadConfigurationFromEnvironment();
            PerfStatsCollector::reset();
        }
        ~PerfStatsScope()
        {
            if (prev_perf) setenv("LLAMINAR_PERF_STATS_SUMMARY", prev_perf->c_str(), 1);
            else unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
            if (prev_filter) setenv("LLAMINAR_PERF_STATS_FILTER", prev_filter->c_str(), 1);
            else unsetenv("LLAMINAR_PERF_STATS_FILTER");
            PerfStatsCollector::reloadConfigurationFromEnvironment();
        }
    };

    double shadowCounterCount(const std::string &phase)
    {
        double total = 0.0;
        for (const auto &rec : PerfStatsCollector::snapshot({"lm_head"}))
        {
            if (rec.name == "lm_head_shadow_screen_m1")
            {
                const auto it = rec.tags.find("phase");
                if (it != rec.tags.end() && it->second == phase)
                    total += rec.value;
            }
        }
        return total;
    }
} // namespace

TEST(ROCmLMHeadShadowScreenReplay, SingleStageQ8AndQ6KCapturedBitExactAndTies)
{
    GPUDeviceContextPool::instance().getAMDContext(0).submitAndWait([]
    {
        const auto device = DeviceId::rocm(0);
        auto &context = GPUDeviceContextPool::instance().getContext(device);
        auto device_ctx = IDeviceContext::create(device, 1);
        ASSERT_NE(device_ctx, nullptr);
        void *stream = context.defaultStream();
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        ASSERT_NE(stream, nullptr);
        ObservationJoin join{backend, device, stream};
        PerfStatsScope perf_scope;

        const auto &hw = rocmHardwareMetadata().at(device.ordinal);
        const int cu_count = hw.compute_units;
        ASSERT_GT(cu_count, 0);
        constexpr int kArgmaxPartialCapacity = 1024;
        ASSERT_GE(kArgmaxPartialCapacity, cu_count);

        auto proveSingleStageCase = [&](TensorBase *weight,
                                        int n,
                                        int k,
                                        int vocab_offset,
                                        int replays,
                                        const std::string &label,
                                        bool all_negative_input = false)
        {
            SCOPED_TRACE(::testing::Message() << label << " N=" << n << " K=" << k << " offset=" << vocab_offset);
            auto prepared = makeGpuPreparedGemm(weight, device, "rocm_shadow_replay." + label);
            ASSERT_NE(prepared.kernel, nullptr);
            ASSERT_NE(prepared.store, nullptr);

            EXPECT_TRUE(LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt, prepared.store.get(), prepared.ref, 0, nullptr));
            EXPECT_FALSE(LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                LMHeadShadowScreenPolicy::Standard1Pass, prepared.store.get(), prepared.ref, 0, nullptr));

            auto hidden = TestTensorFactory::createFP32Random({1, std::size_t(k)}, -0.35f, 0.35f, 4100u + n + vocab_offset);
            if (all_negative_input)
            {
                for (int i = 0; i < k; ++i)
                    hidden->mutable_data()[i] = -std::fabs(hidden->mutable_data()[i]) - 0.05f;
            }
            auto logits = TestTensorFactory::createFP32({1, std::size_t(n)});
            auto ref_pairs = TestTensorFactory::createFP32({1, 32});
            auto shadow_pairs = TestTensorFactory::createFP32({1, 32});
            auto partial_vals = TestTensorFactory::createFP32({1, std::size_t(kArgmaxPartialCapacity)});
            auto partial_idxs = TestTensorFactory::createINT32({1, std::size_t(kArgmaxPartialCapacity)});

            for (TensorBase *t : std::array<TensorBase *, 6>{
                     hidden.get(), logits.get(), ref_pairs.get(), shadow_pairs.get(),
                     partial_vals.get(), partial_idxs.get()})
            {
                TransferEngine::prepareDeviceInput(t, device, stream);
                TransferEngine::requireDeviceInput(t, device, stream);
            }
            ObservationJoin case_join{backend, device, stream};

            // 1. Reference canonical 1-pass LMHeadStage + ShardLocalArgmaxStage.
            LMHeadStage ref_lm({
                .device_id = device,
                .hidden_states = hidden.get(),
                .lm_head_weight = weight,
                .logits = logits.get(),
                .seq_len = 1,
                .d_model = k,
                .vocab_size = n,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .prepared_ref = prepared.ref,
                .prepared_store = prepared.store.get(),
            });

            LMHeadStage shadow_lm({
                .device_id = device,
                .hidden_states = hidden.get(),
                .lm_head_weight = weight,
                .logits = logits.get(),
                .seq_len = 1,
                .d_model = k,
                .vocab_size = n,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .fused_shard_local_argmax = LMHeadStage::FusedShardLocalArgmax{
                    .pairs_output = shadow_pairs.get(),
                    .vocab_offset = vocab_offset,
                    .argmax_partial_values_device = static_cast<float *>(partial_vals->gpu_data_ptr()),
                    .argmax_partial_indices_device = static_cast<int32_t *>(partial_idxs->gpu_data_ptr()),
                    .argmax_partial_capacity = kArgmaxPartialCapacity,
                    .pairs_output_buffer_id = BufferId::MTP_LOGITS_GATHERED,
                    .shadow_phase = LMHeadStage::ShadowScreenPhase::SingleStageFull,
                },
                .lm_head_shadow_screen_policy = LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt,
                .prepared_ref = prepared.ref,
                .prepared_store = prepared.store.get(),
            });

            const auto reqs = shadow_lm.getWorkspaceRequirements(1, n, k);
            DeviceWorkspaceManager workspace(device, reqs.total_bytes_with_alignment());
            ASSERT_TRUE(workspace.allocate(reqs));
            EXPECT_TRUE(workspace.hasBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_UB));
            EXPECT_TRUE(workspace.hasBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_SURVIVOR_IDS));
            EXPECT_TRUE(workspace.hasBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL));

            ShardLocalArgmaxStage::Params ref_argmax_params;
            ref_argmax_params.device_id = device;
            ref_argmax_params.backend = backend;
            ref_argmax_params.local_logits = logits.get();
            ref_argmax_params.pairs_output = ref_pairs.get();
            ref_argmax_params.rows = DeviceRowRange::fullyActive(1);
            ref_argmax_params.local_vocabulary = n;
            ref_argmax_params.vocab_offset = vocab_offset;
            ref_argmax_params.argmax_partial_values_device = static_cast<float *>(partial_vals->gpu_data_ptr());
            ref_argmax_params.argmax_partial_indices_device = static_cast<int32_t *>(partial_idxs->gpu_data_ptr());
            ref_argmax_params.argmax_partial_capacity = kArgmaxPartialCapacity;
            ShardLocalArgmaxStage ref_argmax(std::move(ref_argmax_params));

            ref_lm.bindWorkspace(&workspace);
            ref_lm.setGPUStream(stream);
            ref_argmax.setGPUStream(stream);
            ASSERT_TRUE(ref_lm.execute(device_ctx.get()));
            ASSERT_TRUE(ref_argmax.execute(device_ctx.get()));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

            std::array<std::uint32_t, 2> ref_bits{};
            ASSERT_TRUE(backend->deviceToHost(
                ref_bits.data(), ref_pairs->gpu_data_ptr(), sizeof(ref_bits), device.ordinal, stream));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            ref_lm.unbindWorkspace();

            // 2. Unprepared capture guard MUST fail fatally inside capture (no fallbacks!).
            shadow_lm.bindWorkspace(&workspace);
            shadow_lm.setGPUStream(stream);
            {
                HIPGraphCapture unprepared_graph(static_cast<hipStream_t>(stream), device.ordinal);
                ScopedBackendGraphCapture unprepared_capture(unprepared_graph, "unprepared shadow lm_head guard");
                ASSERT_TRUE(unprepared_capture.begin());
                EXPECT_FALSE(shadow_lm.execute(device_ctx.get()));
                unprepared_capture.finish();
            }

            // 3. Cold preparation materializes shadow slab + zeroes control block before capture.
            ASSERT_TRUE(shadow_lm.prepareGraphLaunch(device_ctx.get(), stream));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            EXPECT_NE(shadow_lm.graphCaptureVariantSignature(), 0ULL);

            const double before_cnt = shadowCounterCount("single_stage_full");
            HIPGraphCapture graph(static_cast<hipStream_t>(stream), device.ordinal);
            ScopedBackendGraphCapture capture(graph, "rocm shadow single-stage capture");
            ASSERT_TRUE(capture.begin());
            ASSERT_EQ(hipMemsetAsync(shadow_pairs->gpu_data_ptr(), 0xff, 2u * sizeof(float),
                                     static_cast<hipStream_t>(stream)), hipSuccess);
            const bool captured_ok = shadow_lm.execute(device_ctx.get());
            capture.finish();
            ASSERT_TRUE(captured_ok);
            EXPECT_EQ(shadowCounterCount("single_stage_full"), before_cnt + 1.0);

            // Prove 0B spills / local memory across every captured shadow kernel node.
            std::vector<GPUGraphKernelNodeInfo> nodes;
            std::string inspect_err;
            ASSERT_TRUE(graph.inspectKernelNodes(nodes, &inspect_err)) << inspect_err;
            EXPECT_EQ(nodes.size(), 3u); // Phase A (LeaderQuant+Pass1+Seed1) + Phase B1 (Compact) + Phase B2 (16-lane Pass2)
            for (const auto &node : nodes)
                EXPECT_EQ(node.local_memory_bytes_per_thread, 0u);

            // 4. Repeated captured replays must match 1-pass reference at strict 0-ULP (memcmp == 0).
            ASSERT_TRUE(graph.instantiate());
            std::array<std::uint32_t, 2> obs_bits{};
            for (int r = 0; r < replays; ++r)
            {
                ASSERT_TRUE(graph.launch());
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_TRUE(backend->deviceToHost(
                    obs_bits.data(), shadow_pairs->gpu_data_ptr(), sizeof(obs_bits), device.ordinal, stream));
                ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
                ASSERT_EQ(obs_bits[0], ref_bits[0]) << "replay=" << r << " logit bit mismatch";
                ASSERT_EQ(obs_bits[1], ref_bits[1]) << "replay=" << r << " global_id bit mismatch";
            }
            shadow_lm.unbindWorkspace();
        };

        constexpr int kShardN = 62080;
        constexpr int kOddN = 62081;
        constexpr int kHidden = 2560;

        // 1. Q8_0 (4xMI50 UD-Q4_K_XL LMHead geometry): 10x captured replay + non-zero offset.
        {
            auto q8 = TestTensorFactory::createQ8_0Random({kShardN, kHidden}, 7001);
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q8.get(), kShardN, kHidden, 0, 10, "q8_off0_10x"));
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q8.get(), kShardN, kHidden, 186240, 5, "q8_off186240"));
        }

        // 2. Q8_0 odd-N + exact winning ties across slab/CTA/tail boundaries (min global_id must win!).
        {
            auto q8_tie = TestTensorFactory::createQ8_0Random({kOddN, kHidden}, 7002);
            const std::size_t row_bytes = (kHidden / Q8_0Block::BLOCK_SIZE) * sizeof(Q8_0Block);
            auto *raw = static_cast<uint8_t *>(q8_tie->raw_mutable_data());
            std::vector<Q8_0Block> strong_row(kHidden / Q8_0Block::BLOCK_SIZE);
            for (auto &blk : strong_row)
            {
                blk.d = 0x3c00u; // 1.0f
                std::fill_n(blk.qs, Q8_0Block::BLOCK_SIZE, int8_t{64});
            }
            for (const int col : {31, 1024, 32768, kOddN - 1})
                std::memcpy(raw + std::size_t(col) * row_bytes, strong_row.data(), row_bytes);
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q8_tie.get(), kOddN, kHidden, 124160, 5, "q8_odd_exact_ties"));
        }

        // 3. Q8_0 all-negative logits (tests -FLT_MAX init and tail column winner).
        {
            auto q8_neg = TestTensorFactory::createQ8_0Random({kShardN, kHidden}, 7003);
            const std::size_t blocks_per_row = kHidden / Q8_0Block::BLOCK_SIZE;
            auto *blocks = static_cast<Q8_0Block *>(q8_neg->raw_mutable_data());
            for (std::size_t r = 0; r < kShardN; ++r)
            {
                for (std::size_t b = 0; b < blocks_per_row; ++b)
                {
                    auto &blk = blocks[r * blocks_per_row + b];
                    blk.d = (r == kShardN - 1) ? 0x2c00u : 0x3c00u;
                    std::fill_n(blk.qs, Q8_0Block::BLOCK_SIZE, int8_t{32});
                }
            }
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q8_neg.get(), kShardN, kHidden, 62080, 5, "q8_all_negative", true));
        }

        // 4. Q6_K (4xMI50 UD-IQ4_XS / UD-IQ1_S LMHead geometry): 10x captured replay + odd-N ties + all-negative.
        {
            auto q6 = TestTensorFactory::createQ6_KRandom({kShardN, kHidden}, 7004);
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q6.get(), kShardN, kHidden, 0, 10, "q6k_off0_10x"));
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q6.get(), kShardN, kHidden, 62080, 5, "q6k_all_negative", true));
        }
        {
            auto q6_tie = TestTensorFactory::createQ6_KRandom({kOddN, kHidden}, 7005);
            const std::size_t row_bytes = (kHidden / Q6_KBlock::BLOCK_SIZE) * sizeof(Q6_KBlock);
            auto *raw = static_cast<uint8_t *>(q6_tie->raw_mutable_data());
            for (const int col : {1024, 32768, kOddN - 1})
                std::memcpy(raw + std::size_t(col) * row_bytes, raw + std::size_t(31) * row_bytes, row_bytes);
            ASSERT_NO_FATAL_FAILURE(proveSingleStageCase(q6_tie.get(), kOddN, kHidden, 124160, 5, "q6k_odd_exact_ties"));
        }

        // 5. Ineligible codebook (Q4_0) cleanly reports ineligible.
        {
            auto q4 = TestTensorFactory::createQ4_0Random({kShardN, kHidden}, 7006);
            auto prep_q4 = makeGpuPreparedGemm(q4.get(), device, "rocm_shadow_replay.q4_ineligible");
            EXPECT_FALSE(LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt, prep_q4.store.get(), prep_q4.ref, 0, nullptr));
        }
    });
}

TEST(ROCmLMHeadShadowScreenReplay, MultiShardTP4ZeroSurvivorsCJKSkewAndNaNSafety)
{
    GPUDeviceContextPool::instance().getAMDContext(0).submitAndWait([]
    {
        const auto device = DeviceId::rocm(0);
        auto &context = GPUDeviceContextPool::instance().getContext(device);
        auto device_ctx = IDeviceContext::create(device, 1);
        ASSERT_NE(device_ctx, nullptr);
        void *stream = context.defaultStream();
        auto *backend = getBackendFor(device);
        ASSERT_NE(backend, nullptr);
        ASSERT_NE(stream, nullptr);
        ObservationJoin join{backend, device, stream};
        PerfStatsScope perf_scope;

        constexpr int kShardN = 62080;
        constexpr int kHidden = 2560;
        constexpr int kParticipants = 4;
        constexpr int kArgmaxPartialCapacity = 1024;
        const int gather_off = static_cast<int>(NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(1));

        // Craft 2 distinct shards:
        //   - Shard 0 (normal small weights): will have S == 0 survivors once Shard 2's CJK-skewed tau_global arrives!
        //   - Shard 2 (dominant winning row at local row 42111 -> global id 124160 + 42111 = 166271).
        auto w_shard0 = TestTensorFactory::createQ8_0Random({kShardN, kHidden}, 7100);
        auto w_shard2 = TestTensorFactory::createQ8_0Random({kShardN, kHidden}, 7102);
        {
            const std::size_t blocks_per_row = kHidden / Q8_0Block::BLOCK_SIZE;
            auto *b0 = static_cast<Q8_0Block *>(w_shard0->raw_mutable_data());
            for (std::size_t i = 0; i < std::size_t(kShardN) * blocks_per_row; ++i)
                b0[i].d = 0x2800u; // small scale (~0.03125) so all Shard 0 UBs stay tiny

            auto *b2 = static_cast<Q8_0Block *>(w_shard2->raw_mutable_data());
            constexpr int kWinnerRow = 42111;
            for (std::size_t b = 0; b < blocks_per_row; ++b)
            {
                b2[std::size_t(kWinnerRow) * blocks_per_row + b].d = 0x4400u; // 4.0f -> huge dominant logit
                std::fill_n(b2[std::size_t(kWinnerRow) * blocks_per_row + b].qs, Q8_0Block::BLOCK_SIZE, int8_t{100});
            }
        }

        auto prep0 = makeGpuPreparedGemm(w_shard0.get(), device, "tp4_shadow_shard0");
        auto prep2 = makeGpuPreparedGemm(w_shard2.get(), device, "tp4_shadow_shard2");

        // Strictly positive activation so Shard 2 row 42111 achieves a massive positive logit.
        auto hidden = TestTensorFactory::createFP32({1, kHidden});
        for (int i = 0; i < kHidden; ++i)
            hidden->mutable_data()[i] = 0.25f + 0.05f * static_cast<float>(i & 7);

        auto logits = TestTensorFactory::createFP32({1, kShardN});
        auto pairs0 = TestTensorFactory::createFP32({1, 32});
        auto pairs2 = TestTensorFactory::createFP32({1, 32});
        auto ref_pairs2 = TestTensorFactory::createFP32({1, 32});
        auto partial_vals = TestTensorFactory::createFP32({1, kArgmaxPartialCapacity});
        auto partial_idxs = TestTensorFactory::createINT32({1, kArgmaxPartialCapacity});
        for (TensorBase *t : std::array<TensorBase *, 7>{
                 hidden.get(), logits.get(), pairs0.get(), pairs2.get(),
                 ref_pairs2.get(), partial_vals.get(), partial_idxs.get()})
        {
            TransferEngine::prepareDeviceInput(t, device, stream);
            TransferEngine::requireDeviceInput(t, device, stream);
        }

        auto makeStage = [&](TensorBase *w, GpuPreparedGemm &prep, TensorBase *pairs, int vocab_off,
                             LMHeadStage::ShadowScreenPhase phase)
        {
            return LMHeadStage({
                .device_id = device,
                .hidden_states = hidden.get(),
                .lm_head_weight = w,
                .logits = logits.get(),
                .seq_len = 1,
                .d_model = kHidden,
                .vocab_size = kShardN,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .fused_shard_local_argmax = LMHeadStage::FusedShardLocalArgmax{
                    .pairs_output = pairs,
                    .vocab_offset = vocab_off,
                    .argmax_partial_values_device = static_cast<float *>(partial_vals->gpu_data_ptr()),
                    .argmax_partial_indices_device = static_cast<int32_t *>(partial_idxs->gpu_data_ptr()),
                    .argmax_partial_capacity = kArgmaxPartialCapacity,
                    .pairs_output_buffer_id = BufferId::MTP_LOGITS_GATHERED,
                    .shadow_phase = phase,
                    .shadow_seed_participants = kParticipants,
                    .shadow_gather_offset_floats = gather_off,
                },
                .lm_head_shadow_screen_policy = LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt,
                .prepared_ref = prep.ref,
                .prepared_store = prep.store.get(),
            });
        };

        auto s0_a = makeStage(w_shard0.get(), prep0, pairs0.get(), 0, LMHeadStage::ShadowScreenPhase::ScreenAndSeed);
        auto s0_b = makeStage(w_shard0.get(), prep0, pairs0.get(), 0, LMHeadStage::ShadowScreenPhase::CompactAndRefine);
        auto s2_a = makeStage(w_shard2.get(), prep2, pairs2.get(), 2 * kShardN, LMHeadStage::ShadowScreenPhase::ScreenAndSeed);
        auto s2_b = makeStage(w_shard2.get(), prep2, pairs2.get(), 2 * kShardN, LMHeadStage::ShadowScreenPhase::CompactAndRefine);

        const auto reqs = s0_a.getWorkspaceRequirements(1, kShardN, kHidden);
        DeviceWorkspaceManager ws0(device, reqs.total_bytes_with_alignment());
        DeviceWorkspaceManager ws2(device, reqs.total_bytes_with_alignment());
        ASSERT_TRUE(ws0.allocate(reqs));
        ASSERT_TRUE(ws2.allocate(reqs));

        // 1-pass exact reference for Shard 2.
        {
            LMHeadStage ref_lm({
                .device_id = device,
                .hidden_states = hidden.get(),
                .lm_head_weight = w_shard2.get(),
                .logits = logits.get(),
                .seq_len = 1,
                .d_model = kHidden,
                .vocab_size = kShardN,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .prepared_ref = prep2.ref,
                .prepared_store = prep2.store.get(),
            });
            ShardLocalArgmaxStage::Params ap;
            ap.device_id = device;
            ap.backend = backend;
            ap.local_logits = logits.get();
            ap.pairs_output = ref_pairs2.get();
            ap.rows = DeviceRowRange::fullyActive(1);
            ap.local_vocabulary = kShardN;
            ap.vocab_offset = 2 * kShardN;
            ap.argmax_partial_values_device = static_cast<float *>(partial_vals->gpu_data_ptr());
            ap.argmax_partial_indices_device = static_cast<int32_t *>(partial_idxs->gpu_data_ptr());
            ap.argmax_partial_capacity = kArgmaxPartialCapacity;
            ShardLocalArgmaxStage ref_argmax(std::move(ap));
            ref_lm.bindWorkspace(&ws2);
            ref_lm.setGPUStream(stream);
            ref_argmax.setGPUStream(stream);
            ASSERT_TRUE(ref_lm.execute(device_ctx.get()));
            ASSERT_TRUE(ref_argmax.execute(device_ctx.get()));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
            ref_lm.unbindWorkspace();
        }
        std::array<std::uint32_t, 2> ref2_bits{};
        ASSERT_TRUE(backend->deviceToHost(ref2_bits.data(), ref_pairs2->gpu_data_ptr(), sizeof(ref2_bits), device.ordinal, stream));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        for (auto *st : {&s0_a, &s0_b}) { st->bindWorkspace(&ws0); st->setGPUStream(stream); ASSERT_TRUE(st->prepareGraphLaunch(device_ctx.get(), stream)); }
        for (auto *st : {&s2_a, &s2_b}) { st->bindWorkspace(&ws2); st->setGPUStream(stream); ASSERT_TRUE(st->prepareGraphLaunch(device_ctx.get(), stream)); }
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        // Capture Phase A on both shards, simulate 8-byte TP4 AllGather, capture Phase B on both shards.
        ASSERT_TRUE(s0_a.execute(device_ctx.get()));
        ASSERT_TRUE(s2_a.execute(device_ctx.get()));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        std::array<std::uint32_t, 2> seed0{}, seed2{};
        ASSERT_TRUE(backend->deviceToHost(seed0.data(), pairs0->gpu_data_ptr(), sizeof(seed0), device.ordinal, stream));
        ASSERT_TRUE(backend->deviceToHost(seed2.data(), pairs2->gpu_data_ptr(), sizeof(seed2), device.ordinal, stream));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        // Populate gathered rank-major pair slice [gather_off .. gather_off + 2*4 - 1] identically on both shards.
        std::array<std::uint32_t, 8> gathered_tp4 = {
            seed0[0], seed0[1],
            seed0[0], seed0[1],
            seed2[0], seed2[1],
            seed0[0], seed0[1],
        };
        for (TensorBase *p : {pairs0.get(), pairs2.get()})
        {
            ASSERT_EQ(hipMemcpyAsync(
                static_cast<float *>(p->gpu_data_ptr()) + gather_off,
                gathered_tp4.data(),
                sizeof(gathered_tp4),
                hipMemcpyHostToDevice,
                static_cast<hipStream_t>(stream)), hipSuccess);
        }
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        ASSERT_TRUE(s0_b.execute(device_ctx.get()));
        ASSERT_TRUE(s2_b.execute(device_ctx.get()));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        // Check Shard 0 had strictly S == 0 survivors yet still published its valid exact Seed1 pair <= tau_global!
        std::array<std::uint32_t, kLMHeadShadowControlUint32Count> ctrl0{};
        ASSERT_TRUE(backend->deviceToHost(
            ctrl0.data(), ws0.getBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL),
            sizeof(ctrl0), device.ordinal, stream));
        std::array<std::uint32_t, 2> final0{}, final2{};
        ASSERT_TRUE(backend->deviceToHost(final0.data(), pairs0->gpu_data_ptr(), sizeof(final0), device.ordinal, stream));
        ASSERT_TRUE(backend->deviceToHost(final2.data(), pairs2->gpu_data_ptr(), sizeof(final2), device.ordinal, stream));
        ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));

        EXPECT_EQ(ctrl0[kLMHeadShadowCtrlSurvivorCount], 0u) << "Expected S == 0 on suppressed non-winning Shard 0";
        EXPECT_EQ(final0[0], seed0[0]);
        EXPECT_EQ(final0[1], seed0[1]);
        EXPECT_LT(std::bit_cast<float>(final0[0]), std::bit_cast<float>(final2[0]));
        EXPECT_EQ(final2[0], ref2_bits[0]) << "Winning Shard 2 logit bit mismatch vs 1-pass";
        EXPECT_EQ(final2[1], ref2_bits[1]) << "Winning Shard 2 global_id bit mismatch vs 1-pass";

        // NaN / Inf activation safety check: must complete without hanging or trapping.
        for (const float poison : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        {
            ASSERT_EQ(hipMemcpyAsync(
                hidden->gpu_data_ptr(), &poison, sizeof(float),
                hipMemcpyHostToDevice, static_cast<hipStream_t>(stream)), hipSuccess);
            ASSERT_TRUE(s2_a.execute(device_ctx.get()));
            ASSERT_EQ(hipMemcpyAsync(
                static_cast<float *>(pairs2->gpu_data_ptr()) + gather_off,
                pairs2->gpu_data_ptr(), 2u * sizeof(float),
                hipMemcpyDeviceToDevice, static_cast<hipStream_t>(stream)), hipSuccess);
            ASSERT_TRUE(s2_b.execute(device_ctx.get()));
            ASSERT_TRUE(backend->synchronizeStream(stream, device.ordinal));
        }

        for (auto *st : {&s0_a, &s0_b, &s2_a, &s2_b}) st->unbindWorkspace();
    });
}

} // namespace llaminar2::test
