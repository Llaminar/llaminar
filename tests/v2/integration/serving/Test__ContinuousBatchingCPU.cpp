/**
 * @file Test__ContinuousBatchingCPU.cpp
 * @brief Real-model continuous batching on a CPU runner.
 *
 * Proves the serving session's core contract against actual model execution:
 * requests share forward steps, a new request enters a slot while others keep
 * decoding (A continues, B finishes, C enters), and every request's tokens are
 * identical to running it alone — greedy and seeded stochastic alike, including
 * a prompt that streams in over several chunks and a cancellation.
 *
 * Requires LLAMINAR_CB_TEST_MODEL (a dense GGUF without MTP heads). The
 * hybrid, routed-expert and MTP fixtures use LLAMINAR_CB_HYBRID_TEST_MODEL,
 * LLAMINAR_CB_MOE_TEST_MODEL, LLAMINAR_CB_MTP_TEST_MODEL and
 * LLAMINAR_CB_MOE_MTP_TEST_MODEL.
 */

#include <gtest/gtest.h>

#include "app/InferenceRunnerAdapter.h"
#include "backends/BackendManager.h"
#include "execution/config/ServingCapacity.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "execution/PromptEmbeddingRows.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include "models/deepseek4/DeepSeekV4ImagePreprocess.h"
#include "utils/PerfStatsCollector.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include "utils/ServingStepTrace.h"
#include "utils/TinyModelGGUF.h"
#ifdef LLAMINAR_TEST_QWEN4EXP_LAYERS
#include "utils/ReducedQwen4ExpGGUF.h"
#endif
#include "utils/TestOrchestrationHelper.h"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <thread>
#include <unistd.h>
#include <algorithm>
#include <map>
#include <set>
#include <chrono>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        constexpr int kCapacity = 4;

        std::vector<int32_t> promptTokens(int length, int salt)
        {
            std::vector<int32_t> tokens;
            tokens.reserve(static_cast<std::size_t>(length));
            std::uint32_t state = 2166136261u ^ static_cast<std::uint32_t>(salt);
            for (int i = 0; i < length; ++i)
            {
                state = state * 16777619u + 977u;
                tokens.push_back(static_cast<int32_t>(100 + state % 30000u));
            }
            return tokens;
        }

        ServingBatchRequest makeRequest(std::uint64_t id, int prompt_length, int max_new,
                                        float temperature, unsigned int seed, int salt = -1)
        {
            ServingBatchRequest request;
            request.id = id;
            request.prompt = promptTokens(prompt_length,
                                          salt < 0 ? static_cast<int>(id) : salt);
            request.max_new_tokens = max_new;
            request.sampling.temperature = temperature;
            request.sampling.top_k = temperature == 0.0f ? 1 : 40;
            request.sampling.top_p = temperature == 0.0f ? 1.0f : 0.95f;
            request.sampling.seed = seed;
            return request;
        }

        struct Outcome
        {
            std::vector<int32_t> tokens;
            ServingFinishReason finish = ServingFinishReason::None;
            int finished_at_step = -1;
            int first_token_step = -1;
            int cached_prompt_tokens = 0;
            std::vector<std::uint64_t> logit_digests;
            int prefix_matched_blocks = 0;
            bool pooled_hit = false;
            std::string pooled_source_tier;
        };

        /** @brief Sum of one PerfStats counter of @p category since the last reset. */
        double perfCounter(const char *category, const char *name)
        {
            double total = 0;
            for (const auto &record : PerfStatsCollector::snapshot({category}))
                if (record.kind == PerfStatRecord::Kind::Counter && record.name == name)
                    total += record.value;
            return total;
        }

        /** @brief Sum of one prefix_kv PerfStats counter since the last reset. */
        double prefixKVCounter(const char *name) { return perfCounter("prefix_kv", name); }

        /** @brief What a request does when an older one needs the rest of the pool. */
        enum class Yields
        {
            Waits,    ///< It stops growing early enough. Without a disk tier.
            MovesOut, ///< Its pages move to disk when they are really needed.
        };

        /** @brief What a session finds on disk. */
        enum class Store
        {
            Empty,
            Kept, ///< The prompts of earlier sessions, as after a restart.
        };

        class ContinuousBatchingCPU : public ::testing::Test
        {
        protected:
            virtual bool prefixCache() const { return false; }
            /** Canonical fixture model under the project root. */
            virtual std::string defaultModel() const { return "models/qwen2.5-0.5b-instruct-q4_0.gguf"; }
            virtual const char *modelOverrideVariable() const { return "LLAMINAR_CB_TEST_MODEL"; }
            virtual void adjust(OrchestrationConfig &) const {}
            /** @brief Requests that the runner must be able to serve at the same time. */
            virtual int capacity() const { return kCapacity; }

            void SetUp() override
            {
                // The V2_Models fixture provides the canonical model under the
                // project root (the test's working directory); the variable
                // only overrides it. A missing model fails: never a skip.
                const char *override_model = std::getenv(modelOverrideVariable());
                const std::string model = override_model && *override_model
                                              ? std::string(override_model)
                                              : defaultModel();
                ASSERT_TRUE(std::filesystem::exists(model)) << "continuous-batching test model missing: " << model;
                if (!hasCPUBackend())
                    initCPUBackend(0);
                OrchestrationConfig config =
                    TestOrchestrationHelper::buildSimpleConfig(model, DeviceId::cpu(), 1024);
                config.serve_mode = true;
                config.batch_size = kCapacity;
                config.deterministic = false;
                config.prefix_cache.enabled = prefixCache();
                config.prefix_cache.ram_budget_bytes = 1ull << 30;
                config.prefix_cache.ram_budget_authored = true;
                adjust(config);
                if (prefixCache())
                {
                    // Hermetic tiers: the default disk tier persists across
                    // processes, which would make a "cold" request warm.
                    char dir[] = "/tmp/llaminar-cb-prefix-XXXXXX";
                    ASSERT_NE(::mkdtemp(dir), nullptr);
                    config.prefix_cache.disk_dir = store_directory_ = dir;
                }
                runner_ = TestOrchestrationHelper::create(config);
                ASSERT_NE(runner_, nullptr);
                ASSERT_TRUE(runner_->initialize()) << runner_->lastError();
                ASSERT_GE(runner_->servingBatchCapacity(), capacity())
                    << "runner does not serve continuous batches";
            }

            void TearDown() override
            {
                runner_.reset(); // Its shutdown still writes there.
                if (!store_directory_.empty()) std::filesystem::remove_all(store_directory_);
            }

            /** @brief Remove the prompts that earlier sessions of the pool left on disk.
             * The archive of a ring cache belongs to the live runner. */
            void clearStore()
            {
                if (!prefixCache()) return;
                std::vector<std::filesystem::path> stores;
                for (const auto &entry : std::filesystem::directory_iterator(store_directory_))
                    if (entry.path().filename().string().starts_with("pooled-kv.")) stores.push_back(entry.path());
                for (const auto &store : stores) std::filesystem::remove_all(store);
            }

            /** Run requests through a session of their own; `entries[step]` submits at that step.
             * @param store Whether it finds what earlier sessions left on disk. */
            std::map<std::uint64_t, Outcome> run(
                const std::map<int, std::vector<ServingBatchRequest>> &entries,
                const std::map<int, std::uint64_t> &cancels = {}, int capacity = kCapacity, Store store = Store::Empty)
            {
                if (store == Store::Empty) clearStore();
                std::map<std::uint64_t, Outcome> outcomes;
                EXPECT_TRUE(runner_->beginServingBatch(capacity)) << runner_->lastError();
                for (int step = 0; step < 400; ++step)
                {
                    if (step && step == after_first_write_) giveTheDiskTime();
                    if (auto it = entries.find(step); it != entries.end())
                        for (const auto &request : it->second)
                            EXPECT_TRUE(runner_->submitServingRequest(request));
                    if (auto it = cancels.find(step); it != cancels.end())
                        runner_->cancelServingRequest(it->second);
                    for (const auto &event : runner_->stepServingBatch())
                    {
                        Outcome &outcome = outcomes[event.id];
                        if (!event.tokens.empty() && outcome.first_token_step < 0)
                            outcome.first_token_step = step;
                        outcome.tokens.insert(outcome.tokens.end(), event.tokens.begin(), event.tokens.end());
                        outcome.cached_prompt_tokens = std::max(outcome.cached_prompt_tokens,
                                                                event.cached_prompt_tokens);
                        outcome.prefix_matched_blocks =
                            std::max(outcome.prefix_matched_blocks, event.prefix_matched_blocks);
                        outcome.pooled_hit = outcome.pooled_hit || event.pooled_hit;
                        if (outcome.pooled_source_tier.empty())
                            outcome.pooled_source_tier = event.pooled_source_tier;
                        outcome.logit_digests.insert(outcome.logit_digests.end(),
                                                     event.logit_digests.begin(), event.logit_digests.end());
                        if (event.finished())
                        {
                            EXPECT_EQ(outcome.finish, ServingFinishReason::None) << "finished twice";
                            EXPECT_TRUE(event.error.empty()) << event.error;
                            outcome.finish = event.finish;
                            outcome.finished_at_step = step;
                        }
                    }
                    bool more_entries = false;
                    for (const auto &[at, _] : entries)
                        more_entries = more_entries || at > step;
                    if (runner_->servingBatchIdle() && !more_entries)
                        break;
                }
                runner_->endServingBatch();
                return outcomes;
            }

            /**
             * @brief Step the session until the disk tier has a complete prompt.
             *
             * Steps do not wait for a disk, and disks differ in speed. A pool with room for
             * more states writes nothing yet; then this ends after two seconds.
             */
            void giveTheDiskTime()
            {
                const auto stored = [&] {
                    const auto sources = runner_->prefixCacheTelemetrySources();
                    const auto disk = sources.empty() ? nullptr : sources.front().publisher->sources().disk;
                    return disk && disk->snapshot().entries > 0;
                };
                for (int wait = 0; wait < 2000 && !stored(); ++wait)
                {
                    EXPECT_TRUE(runner_->stepServingBatch().empty()) << "nothing else runs meanwhile";
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }

            /** Tokens of @p request generated alone. */
            Outcome solo(const ServingBatchRequest &request)
            {
                return run({{0, {request}}}).at(request.id);
            }

            /**
             * Requests whose peaks together exceed the pool start together, all
             * finish, and each has exactly the logits and tokens of its solo run.
             */
            void checkOvercommittedPeaks(std::vector<ServingBatchRequest> requests, Yields expected)
            {
                std::map<std::uint64_t, Outcome> alone;
                for (auto &request : requests)
                {
                    request.record_logit_digests = true;
                    alone[request.id] = solo(request);
                }
                setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
                setenv("LLAMINAR_PERF_STATS_FILTER", "prefix_kv,serving", 1);
                PerfStatsCollector::reset();
                const auto together = run({{0, requests}});
                ASSERT_EQ(together.size(), requests.size());
                for (const auto &request : requests)
                {
                    const auto &outcome = together.at(request.id), &expected_outcome = alone.at(request.id);
                    EXPECT_EQ(outcome.finish, ServingFinishReason::Length) << "request " << request.id;
                    EXPECT_EQ(outcome.tokens.size(), static_cast<std::size_t>(request.max_new_tokens)) << "request " << request.id;
                    EXPECT_EQ(outcome.tokens, expected_outcome.tokens) << "request " << request.id;
                    EXPECT_EQ(outcome.logit_digests, expected_outcome.logit_digests) << "request " << request.id;
                }
                EXPECT_EQ(perfCounter("serving", "pool_admission_waits"), 0.0) << "all of them start at once";
                EXPECT_EQ(perfCounter("serving", "pool_admission_refusals"), 0.0);
                EXPECT_EQ(perfCounter("serving", "pool_step_refusals"), 0.0);
                const auto suspensions = prefixKVCounter("pooled_suspensions");
                EXPECT_EQ(prefixKVCounter("pooled_returns"), suspensions);
                if (expected == Yields::MovesOut)
                {
                    EXPECT_GT(suspensions, 0.0);
                    EXPECT_GT(prefixKVCounter("pooled_suspended_frames_demoted"), 0.0);
                }
                else
                {
                    EXPECT_EQ(suspensions, 0.0);
                    EXPECT_EQ(prefixKVCounter("pooled_reclaim_shortfalls"), 0.0);
                    EXPECT_GT(prefixKVCounter("pooled_plan_held_rows"), 0.0) << "they cannot all grow in lockstep";
                }
                unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
                unsetenv("LLAMINAR_PERF_STATS_FILTER");
                PerfStatsCollector::reset();
            }

            /**
             * @brief Every request alone on the scalar path over a ring cache (oracle).
             *
             * The serving runner retires first, so that only one model is in memory.
             */
            std::map<std::uint64_t, Outcome> scalarReference(const std::vector<ServingBatchRequest> &requests)
            {
                OrchestrationConfig config = runner_->config();
                runner_.reset();
                config.serve_mode = false; // Only HTTP serving takes the pool.
                config.batch_size = 1;
                config.prefix_cache.enabled = false;
                runner_ = TestOrchestrationHelper::create(config);
                std::map<std::uint64_t, Outcome> outcomes;
                if (!runner_ || !runner_->initialize())
                {
                    ADD_FAILURE() << "scalar reference runner: " << (runner_ ? runner_->lastError() : "");
                    return outcomes;
                }
                EXPECT_FALSE(runner_->servingBatchUnsupportedReason().empty()) << "the oracle must not run on the pool";
                runner_->setSkipLogitsGatherDecode(false); // Greedy steps, too, compute all logits.
                for (const auto &request : requests)
                {
                    auto &outcome = outcomes[request.id];
                    runner_->setSamplingParams(request.sampling);
                    if (request.prompt_rows) EXPECT_TRUE(runner_->setNextPromptEmbeddingRows(request.prompt_rows));
                    EXPECT_TRUE(runner_->prefill(request.prompt)) << runner_->lastError();
                    while (outcome.tokens.size() < static_cast<std::size_t>(request.max_new_tokens))
                    {
                        const auto step = runner_->decodeStep();
                        if (!step.error.empty() || step.tokens.size() != 1)
                        {
                            ADD_FAILURE() << "scalar decode of request " << request.id << ": " << step.error;
                            return outcomes;
                        }
                        outcome.tokens.push_back(step.tokens.front());
                        if (request.record_logit_digests)
                        {
                            const float *logits = runner_->lastLogits();
                            if (!logits) { ADD_FAILURE() << "no logits for request " << request.id; return outcomes; }
                            outcome.logit_digests.push_back(decisionDigest(logits));
                        }
                    }
                    outcome.finish = ServingFinishReason::Length;
                    runner_->clearCache();
                }
                return outcomes;
            }

            /** @return The digest that the session records for a decision with these logits. */
            std::uint64_t decisionDigest(const float *logits) const
            {
                std::uint64_t digest = 1469598103934665603ull;
                for (const auto byte : std::as_bytes(std::span(logits, static_cast<std::size_t>(runner_->vocabSize()))))
                    digest = (digest ^ std::to_integer<std::uint64_t>(byte)) * 1099511628211ull;
                return digest;
            }

            /** @brief Every request's tokens and decision-logit digests equal the oracle. */
            void expectSameAs(const std::map<std::uint64_t, Outcome> &got,
                              const std::map<std::uint64_t, Outcome> &want, const char *what)
            {
                ASSERT_EQ(got.size(), want.size()) << what;
                for (const auto &[id, expected] : want)
                {
                    const auto &actual = got.at(id);
                    EXPECT_EQ(actual.finish, expected.finish) << what << " request " << id;
                    EXPECT_EQ(actual.tokens, expected.tokens) << what << " request " << id;
                    EXPECT_EQ(actual.logit_digests, expected.logit_digests) << what << " request " << id;
                }
            }

            std::unique_ptr<IOrchestrationRunner> runner_;
            std::string store_directory_;
            int after_first_write_ = 0; ///< Before this step run() gives the disk time; zero never waits.
        };

        /** @test R53 §8.3/§8.4 on the REAL model: a pooled serving session
         * admits a pool bounded by the prefix-cache RAM budget, a finished
         * request's prefix is retained, and a later request with the SAME
         * prompt content is restored — the event carries pooled_hit + the
         * restored-row count and the storage tier. */
        class PooledCPUBatching : public ContinuousBatchingCPU
        {
        protected:
            void checkTerminalBoundary(bool terminal_enabled);
            // Prefix reuse on the pool follows --prefix-cache; the base then
            // installs a hermetic disk directory.
            bool prefixCache() const override { return true; }
            void adjust(OrchestrationConfig &config) const override
            {
                config.kv_cache_precision = "fp32";
                // Explicit serving geometry: 8-token pages (the prefix-cache
                // block) and 64-token prefill chunks keep these boundary cases
                // at several pages per chunk.
                config.prefix_cache.block_size = 8;
                config.prefill_max_bucket_size = 64;
                // The RAM budget bounds the whole packed pool. Do not increase
                // it to make a particular topology fit; the planner must cover
                // the packed whole-layer BOM.
                config.prefix_cache.ram_budget_bytes = 1024ull * 1024ull * 1024ull;
                config.prefix_cache.ram_budget_authored = true;
                // Tiered storage adds the disk tier on CPU; its directory is
                // the hermetic prefix directory set by the base fixture.
                config.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
                config.prefix_cache.disk_budget_bytes = 64ull * 1024ull * 1024ull;
            }
        };

        /** @test Cold duplicates share the producer's completed multi-chunk
         * prompt while it is still decoding. Decisions stay request-local. */
        TEST_F(PooledCPUBatching, ColdDuplicatesJoinAfterPrefillAndOverlapDecode)
        {
            auto first = makeRequest(1, 143, 8, 0.0f, 42);
            first.record_logit_digests = true;
            auto second = first;
            second.id = 2;
            // The key labels a client's request group; it never blocks reuse.
            first.prompt_cache_key = "session-a";
            second.prompt_cache_key = "session-b";
            const auto batch = run({{0, {first, second}}});
            ASSERT_EQ(batch.size(), 2u);
            const auto &a = batch.at(1);
            const auto &b = batch.at(2);
            ASSERT_EQ(a.finish, ServingFinishReason::Length);
            ASSERT_EQ(b.finish, a.finish);
            EXPECT_EQ(a.cached_prompt_tokens, 0);
            EXPECT_EQ(b.cached_prompt_tokens, 143);
            EXPECT_EQ(b.pooled_source_tier, "ram");
            EXPECT_LT(b.first_token_step, a.finished_at_step);
            ASSERT_EQ(a.logit_digests.size(), 8u);
            EXPECT_EQ(b.logit_digests, a.logit_digests);
            EXPECT_EQ(b.tokens, a.tokens);
        }

        /** @test A divergent question gets only its common KV, never the
         * previous answer's terminal logits. An exact repeat with a new
         * sampling seed uses the same logits but owns its decisions. */
        TEST_F(PooledCPUBatching, ChangedQuestionAndReseededRepeatMatchIndependentColdDecisions)
        {
            auto original = makeRequest(1, 95, 3, 0.0f, 42);
            auto changed = makeRequest(2, 89, 5, 0.8f, 125);
            std::copy_n(original.prompt.begin(), 73, changed.prompt.begin());
            ASSERT_NE(original.prompt[73], changed.prompt[73]);
            changed.record_logit_digests = true;
            auto repeat = changed;
            repeat.id = 3;
            repeat.sampling.seed = 488;
            const auto cold_changed = solo(changed);
            const auto cold_repeat = solo(repeat);
            ASSERT_EQ(cold_changed.cached_prompt_tokens, 0);
            ASSERT_EQ(cold_repeat.cached_prompt_tokens, 0);
            const auto warm = run({{0, {original}}, {12, {changed}}, {24, {repeat}}}, {}, 1);
            ASSERT_EQ(warm.at(2).cached_prompt_tokens, 73);
            ASSERT_EQ(warm.at(3).cached_prompt_tokens, 89);
            for (const auto &[id, cold] : std::map<std::uint64_t, Outcome>{{2, cold_changed}, {3, cold_repeat}})
            {
                ASSERT_EQ(cold.logit_digests.size(), 5u);
                EXPECT_EQ(warm.at(id).pooled_source_tier, "ram");
                EXPECT_EQ(warm.at(id).logit_digests, cold.logit_digests);
                EXPECT_EQ(warm.at(id).tokens, cold.tokens);
                EXPECT_EQ(warm.at(id).finish, cold.finish);
            }
        }

        /** @test A prompt that was only in RAM is on disk after a normal end. The next
         * session starts from it and computes nothing. */
        TEST_F(PooledCPUBatching, PromptsSurviveANormalEnd)
        {
            auto request = makeRequest(1, 143, 4, 0.0f, 42);
            request.record_logit_digests = true;
            const auto cold = solo(request);
            ASSERT_EQ(cold.cached_prompt_tokens, 0);
            const auto warm = run({{0, {request}}}, {}, kCapacity, Store::Kept).at(1);
            EXPECT_EQ(warm.cached_prompt_tokens, 143);
            EXPECT_EQ(warm.pooled_source_tier, "disk");
            EXPECT_EQ(warm.logit_digests, cold.logit_digests);
            EXPECT_EQ(warm.tokens, cold.tokens);
        }

        /** @test One seat keeps many conversations: the index is bounded by the
         * planned roots, not by the seat count. */
        TEST_F(PooledCPUBatching, OneSeatKeepsEveryIdleConversation)
        {
            constexpr int kPrompts = 9; // More than twice kCapacity.
            std::map<int, std::vector<ServingBatchRequest>> entries;
            for (int i = 0; i < 2 * kPrompts; ++i)
            {
                auto request = makeRequest(i + 1, 40, 2, 0.0f, 1, 900 + i % kPrompts);
                request.record_logit_digests = true;
                entries[i * 6].push_back(request);
            }
            const auto got = run(entries, {}, 1);
            for (int i = 0; i < kPrompts; ++i)
            {
                const auto &cold = got.at(i + 1), &warm = got.at(kPrompts + i + 1);
                EXPECT_EQ(cold.cached_prompt_tokens, 0) << i;
                EXPECT_EQ(warm.cached_prompt_tokens, 40) << i;
                EXPECT_EQ(warm.logit_digests, cold.logit_digests) << i;
            }
        }

        /** @test Cancelling the producer mid-chunk releases its incomplete
         * record; a queued duplicate starts fresh without sealing the session. */
        TEST_F(PooledCPUBatching, CancelledProducerReleasesColdDuplicate)
        {
            auto first = makeRequest(1, 143, 4, 0.0f, 42);
            first.record_logit_digests = true;
            auto second = first;
            second.id = 2;
            const auto expected = solo(second);
            const auto batch = run({{0, {first, second}}}, {{1, first.id}});
            ASSERT_EQ(batch.size(), 2u);
            EXPECT_EQ(batch.at(1).finish, ServingFinishReason::Cancelled);
            const auto &b = batch.at(2);
            ASSERT_EQ(b.finish, ServingFinishReason::Length);
            EXPECT_EQ(b.cached_prompt_tokens, 0);
            ASSERT_EQ(expected.logit_digests.size(), 4u);
            EXPECT_EQ(b.logit_digests, expected.logit_digests);
            EXPECT_EQ(b.tokens, expected.tokens);
        }

        TEST_F(PooledCPUBatching, PooledServingMissThenSamePrefixHitFromRetainedBacking)
        {
            // Request A: prefill 64 rows, 6 decode steps, then retire. Its
            // retirement keeps the prompt prefix as retained pool backing.
            const auto first = makeRequest(1, 64, 6, 0.0f, 42, 7);
            // Request B: the SAME prompt content (same retention/key identity
            // policy), submitted AFTER A retired; the pooled restore must
            // hit the stored prefix.
            const auto second = makeRequest(2, 64, 6, 0.0f, 42, 7);
            ASSERT_TRUE(runner_->beginServingBatch(kCapacity)) << runner_->lastError();
            ASSERT_TRUE(runner_->submitServingRequest(first));
            std::map<std::uint64_t, Outcome> outcomes;
            bool second_submitted = false;
            // A retired prefix is store-resident only after A retires; B is
            // submitted at step 60 (the fixture retires a 6-step request at
            // most ~10 steps), so B sees the pooled store as a HIT.
            for (int step = 0; step < 400; ++step)
            {
                if (step == 60 && !second_submitted)
                {
                    // The first request has retired by now (6 decode steps at
                    // most with this fixture); its prefix is store-resident.
                    ASSERT_TRUE(runner_->submitServingRequest(second));
                    second_submitted = true;
                }
                for (const auto &event : runner_->stepServingBatch())
                {
                    Outcome &outcome = outcomes[event.id];
                    if (!event.tokens.empty() && outcome.first_token_step < 0)
                        outcome.first_token_step = step;
                    outcome.tokens.insert(outcome.tokens.end(), event.tokens.begin(), event.tokens.end());
                    outcome.cached_prompt_tokens = std::max(outcome.cached_prompt_tokens,
                                                            event.cached_prompt_tokens);
                    outcome.pooled_hit = outcome.pooled_hit || event.pooled_hit;
                    if (outcome.pooled_source_tier.empty())
                        outcome.pooled_source_tier = event.pooled_source_tier;
                    if (event.finished())
                    {
                        EXPECT_TRUE(event.error.empty()) << event.error;
                        outcome.finish = event.finish;
                        outcome.finished_at_step = step;
                    }
                }
                if (outcomes.count(1) &&
                    outcomes[1].finish != ServingFinishReason::None &&
                    second_submitted && runner_->servingBatchIdle())
                    break;
            }
            runner_->endServingBatch();
            ASSERT_TRUE(outcomes.count(1));
            ASSERT_TRUE(outcomes.count(2));
            EXPECT_FALSE(outcomes[1].pooled_hit);
            EXPECT_EQ(outcomes[1].cached_prompt_tokens, 0);
            EXPECT_EQ(outcomes[1].pooled_source_tier, "-") << "a miss names no source tier";
            EXPECT_TRUE(outcomes[2].pooled_hit);
            EXPECT_EQ(outcomes[2].cached_prompt_tokens, 64)
                << "the exact hit restores both KV and the final prompt logits";
            // With RAM headroom the retired prefix stays as retained pool
            // backing; it reaches disk only under RAM pressure.
            EXPECT_EQ(outcomes[2].pooled_source_tier, "ram");
            EXPECT_FALSE(outcomes[2].tokens.empty());
            EXPECT_EQ(outcomes[2].finish, outcomes[1].finish);
            EXPECT_EQ(outcomes[2].tokens, outcomes[1].tokens);
        }

        /** @brief A pool holding about one full-context request, so a few idle prefixes fill it. */
        class PooledCPUBatchingTightPool : public PooledCPUBatching
        {
        protected:
            void checkIdlePrefixReclaim(bool terminal_enabled);

            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatching::adjust(config);
                // 28 MiB of FP32 pages is about 140 frames of 8 tokens at this
                // geometry: just over one 1024-token request.
                config.prefix_cache.ram_budget_bytes = 28ull * 1024ull * 1024ull;
                config.prefix_cache.ram_budget_authored = true;
            }
        };

        /** @brief Requests of 53 pages each at their peak. The last one samples, so its random position counts too. */
        std::vector<ServingBatchRequest> longRequests(int count)
        {
            std::vector<ServingBatchRequest> requests;
            for (int i = 0; i < count; ++i)
                requests.push_back(makeRequest(11 + static_cast<std::uint64_t>(i), 360, 60, i + 1 == count ? 0.8f : 0.0f, 42, 31 + i));
            return requests;
        }

        TEST_F(PooledCPUBatchingTightPool, YoungestRequestsMoveOutAndFinishExactly)
        {
            checkOvercommittedPeaks(longRequests(4), Yields::MovesOut);
        }

        class PooledCPUBatchingTightPoolRamOnly : public PooledCPUBatchingTightPool
        {
            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatchingTightPool::adjust(config);
                config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
            }
        };

        TEST_F(PooledCPUBatchingTightPoolRamOnly, RequestsWaitForEachOtherAndFinishExactly)
        {
            checkOvercommittedPeaks(longRequests(3), Yields::Waits);
        }

        /**
         * Idle retained prefixes yield their frames to running work on the real
         * model. Two retired 480-token prompts hold most of a pool sized for
         * about one full-context request; the next request's prefill needs
         * more frames than are free, so the oldest idle prefix goes to disk
         * before the step runs. That prefix later returns as a disk hit,
         * whose restore again needs frames that idle state gives back, and its
         * tokens equal the cold run.
         */
        void PooledCPUBatchingTightPool::checkIdlePrefixReclaim(bool terminal_enabled)
        {
            setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
            setenv("LLAMINAR_PERF_STATS_FILTER", "prefix_kv", 1);
            PerfStatsCollector::reset();
            // One serving session holds the pool and its retained prefixes
            // across requests, as the server does. Each request is submitted
            // after the previous one retired.
            ASSERT_TRUE(runner_->beginServingBatch(kCapacity)) << runner_->lastError();
            struct EndSession
            {
                IOrchestrationRunner *runner;
                ~EndSession() { runner->endServingBatch(); }
            } end_session{runner_.get()};
            const auto serve = [&](const ServingBatchRequest &request) {
                Outcome outcome;
                EXPECT_TRUE(runner_->submitServingRequest(request));
                for (int step = 0; step < 400 && outcome.finish == ServingFinishReason::None; ++step)
                    for (const auto &event : runner_->stepServingBatch())
                    {
                        if (event.id != request.id) continue;
                        outcome.tokens.insert(outcome.tokens.end(), event.tokens.begin(), event.tokens.end());
                        outcome.logit_digests.insert(outcome.logit_digests.end(),
                            event.logit_digests.begin(), event.logit_digests.end());
                        outcome.cached_prompt_tokens =
                            std::max(outcome.cached_prompt_tokens, event.cached_prompt_tokens);
                        outcome.pooled_hit = outcome.pooled_hit || event.pooled_hit;
                        if (outcome.pooled_source_tier.empty())
                            outcome.pooled_source_tier = event.pooled_source_tier;
                        if (event.finished())
                        {
                            EXPECT_TRUE(event.error.empty()) << "request " << request.id << ": " << event.error;
                            outcome.finish = event.finish;
                        }
                    }
                EXPECT_TRUE(runner_->servingBatchIdle());
                return outcome;
            };
            auto oldest = makeRequest(1, 480, 4, 0.0f, 42, 11);
            oldest.record_logit_digests = true;
            const auto cold = serve(oldest);
            ASSERT_EQ(cold.finish, ServingFinishReason::Length);
            EXPECT_EQ(prefixKVCounter("pooled_reclaim_records"), 0.0);
            // Two more distinct prompts: the second one's prefill cannot fit
            // beside two idle prefixes.
            for (std::uint64_t id : {2u, 3u})
            {
                const auto filler = serve(makeRequest(id, 480, 4, 0.0f, 42, 20 + static_cast<int>(id)));
                EXPECT_EQ(filler.finish, ServingFinishReason::Length) << "request " << id;
                EXPECT_FALSE(filler.pooled_hit);
            }
            EXPECT_GT(prefixKVCounter("pooled_reclaim_frames_demoted"), 0.0)
                << "a running prefill took frames from idle state";
            EXPECT_EQ(prefixKVCounter("pooled_reclaim_frames_dropped"), 0.0)
                << "with a disk tier idle backing is written, never dropped";
            EXPECT_EQ(prefixKVCounter("pooled_reclaim_shortfalls"), 0.0);
            const double demoted_before_hit = prefixKVCounter("pooled_reclaim_frames_demoted");

            auto again = oldest;
            again.id = 4;
            const auto warm = serve(again);
            EXPECT_TRUE(warm.pooled_hit);
            EXPECT_EQ(warm.pooled_source_tier, "disk") << "the oldest prefix was the reclaim victim";
            EXPECT_EQ(warm.cached_prompt_tokens, terminal_enabled ? 480 : 479);
            ASSERT_EQ(cold.logit_digests.size(), 4u);
            EXPECT_EQ(warm.logit_digests, cold.logit_digests);
            EXPECT_EQ(warm.finish, cold.finish);
            EXPECT_EQ(warm.tokens, cold.tokens);
            EXPECT_GT(prefixKVCounter("pooled_reclaim_frames_demoted"), demoted_before_hit)
                << "the disk restore also took frames from idle state";
            EXPECT_EQ(prefixKVCounter("pooled_reclaim_shortfalls"), 0.0);
            unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
            unsetenv("LLAMINAR_PERF_STATS_FILTER");
            PerfStatsCollector::reset();
        }

        TEST_F(PooledCPUBatchingTightPool, IdlePrefixesYieldFramesToRunningRequests)
        {
            checkIdlePrefixReclaim(true);
        }

        /** @brief The default CPU codec uses about half the bytes per frame.
         * Keep room for one full context but not three 480-token histories. */
        class PooledCPUBatchingTightPoolQ16 : public PooledCPUBatchingTightPool
        {
        protected:
            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatchingTightPool::adjust(config);
                config.kv_cache_precision = "auto";
                // Preserve the 15 MiB native pool (149 frames) in both
                // modes. Charge the exact four Qwen2.5 FP32 rows separately.
                config.prefix_cache.ram_budget_bytes = (15ull << 20) + kCapacity * 151936u * sizeof(float);
            }
        };

        TEST_F(PooledCPUBatchingTightPoolQ16, YoungestRequestsMoveOutAndFinishExactly)
        {
            checkOvercommittedPeaks(longRequests(4), Yields::MovesOut);
        }

        TEST_F(PooledCPUBatchingTightPoolQ16, IdlePrefixesYieldFramesToRunningRequests)
        {
            checkIdlePrefixReclaim(true);
        }

        /** @brief The codecs without a suite of their own, with as many pages as the FP32 pool. */
        class PooledCPUBatchingCodec : public PooledCPUBatchingTightPool,
                                       public ::testing::WithParamInterface<const char *>
        {
        protected:
            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatchingTightPool::adjust(config);
                config.kv_cache_precision = GetParam();
                // Qwen2.5-0.5B: 24 layers with 2 KV heads of 64 coordinates. Four terminal rows
                // and the page table come on top of the pages.
                const auto frame = 24 * KVNativeStorageLayout::forCPUPages(
                    parseKVStorageFormat(GetParam()), 2, 64).archivePayload(8).totalBytes();
                config.prefix_cache.ram_budget_bytes =
                    146 * frame + kCapacity * 151936u * sizeof(float) + (256u << 10);
            }
        };

        /** @test A prompt and one that shares its first 90 tokens get the logits of the same codec in a ring cache. */
        TEST_P(PooledCPUBatchingCodec, PagesGiveTheLogitsOfTheRing)
        {
            auto first = makeRequest(1, 143, 6, 0.0f, 42);
            auto second = makeRequest(2, 150, 6, 0.8f, 7);
            std::copy_n(first.prompt.begin(), 90, second.prompt.begin());
            ASSERT_NE(first.prompt[90], second.prompt[90]);
            first.record_logit_digests = second.record_logit_digests = true;
            const std::map<int, std::vector<ServingBatchRequest>> entries{{0, {first}}, {12, {second}}};
            const auto pooled = run(entries);
            ASSERT_EQ(pooled.at(1).logit_digests.size(), 6u);
            EXPECT_EQ(pooled.at(1).pooled_source_tier, "-");
            EXPECT_EQ(pooled.at(2).cached_prompt_tokens, 90);
            expectSameAs(scalarReference({first, second}), pooled, "ring oracle");
        }

        TEST_P(PooledCPUBatchingCodec, YoungestRequestsMoveOutAndFinishExactly)
        {
            checkOvercommittedPeaks(longRequests(4), Yields::MovesOut);
        }

        TEST_P(PooledCPUBatchingCodec, IdlePrefixesYieldFramesToRunningRequests)
        {
            checkIdlePrefixReclaim(true);
        }

        INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledCPUBatchingCodec, ::testing::Values("fp16", "q8_1", "tq4", "tq"),
            [](const auto &info) { return std::string(info.param); });

        class PooledCPUBatchingTightPoolQ16Off : public PooledCPUBatchingTightPoolQ16
        {
            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatchingTightPoolQ16::adjust(config);
                config.prefix_cache.ram_budget_bytes = 15ull << 20;
                config.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::Off;
            }
        };

        TEST_F(PooledCPUBatchingTightPoolQ16Off, KVOnlyDiskHitRecomputesLastRow)
        {
            checkIdlePrefixReclaim(false);
        }

        /**
         * @brief Capture authentic terminal-prefill output and the input intervals seen by the worker.
         *
         * This diagnostic owns byte copies in the test, not in the serving
         * implementation. Slot reuse explicitly rebinds the active request.
         */
        class PackedBoundaryRecorder final : public IServingTraceRecorder
        {
        public:
            struct Request
            {
                std::size_t prompt_tokens = 0;
                std::size_t restored = 0;
                std::size_t consumed = 0;
                std::vector<std::pair<std::size_t, std::size_t>> prompt_forwards;
                std::vector<float> first_logits;
            };

            /** @copydoc IServingTraceRecorder::admitted */
            void admitted(const ServingBatchRequest &request, int slot, int restored) override
            {
                ASSERT_GE(restored, 0);
                ASSERT_LE(static_cast<std::size_t>(restored), request.prompt.size());
                slots_[slot] = request.id;
                auto &data = requests[request.id];
                data.prompt_tokens = request.prompt.size();
                data.restored = static_cast<std::size_t>(restored);
                data.consumed = data.restored;
            }

            void restoredTerminal(int slot, std::span<const float> logits) override
            {
                auto &data = requests.at(slots_.at(slot));
                ASSERT_EQ(data.consumed, data.prompt_tokens);
                ASSERT_TRUE(data.first_logits.empty());
                data.first_logits.assign(logits.begin(), logits.end());
            }

            /** @copydoc IServingTraceRecorder::forwarded */
            void forwarded(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows,
                const std::vector<const float *> &logits, int vocab) override
            {
                ASSERT_EQ(slots.size(), rows.size());
                ASSERT_EQ(slots.size(), logits.size());
                for (std::size_t row = 0; row < rows.size(); ++row)
                {
                    auto &data = requests.at(slots_.at(slots[row]));
                    if (data.consumed >= data.prompt_tokens) continue;
                    data.prompt_forwards.emplace_back(data.consumed, rows[row].size());
                    data.consumed += rows[row].size();
                    ASSERT_LE(data.consumed, data.prompt_tokens);
                    if (data.consumed == data.prompt_tokens)
                    {
                        ASSERT_NE(logits[row], nullptr);
                        ASSERT_GT(vocab, 0);
                        data.first_logits.assign(logits[row], logits[row] + vocab);
                    }
                }
            }

            /** @copydoc IServingTraceRecorder::stepped */
            void stepped(const std::vector<ServingBatchEvent> &) override {}

            std::map<std::uint64_t, Request> requests;

        private:
            std::map<int, std::uint64_t> slots_;
        };

        /** @test S6 composed aligned, short and partial-block cold/warm terminal boundaries. */
        void PooledCPUBatching::checkTerminalBoundary(bool terminal_enabled)
        {
            ASSERT_TRUE(runner_->config().prefill_max_bucket_size.has_value());
            const auto chunk = *runner_->config().prefill_max_bucket_size;
            ASSERT_GT(chunk, 0);
            for (const int capacity : {1, 3})
            {
                SCOPED_TRACE(capacity);
                auto run = [&](const std::vector<ServingBatchRequest> &requests, bool together,
                    std::map<std::uint64_t, Outcome> &out, PackedBoundaryRecorder &recorder) {
                    std::size_t next = 0;
                    for (int tick = 0; tick < 240 && (next < requests.size() || !runner_->servingBatchIdle()); ++tick)
                    {
                        if (next < requests.size() && runner_->servingBatchIdle())
                        {
                            const auto end = std::min(next + static_cast<std::size_t>(together ? capacity : 1), requests.size());
                            while (next < end) ASSERT_TRUE(runner_->submitServingRequest(requests[next++])) << runner_->lastError();
                        }
                        for (const auto &event : runner_->stepServingBatch())
                        {
                            auto &result = out[event.id];
                            result.tokens.insert(result.tokens.end(), event.tokens.begin(), event.tokens.end());
                            result.cached_prompt_tokens = std::max(result.cached_prompt_tokens, event.cached_prompt_tokens);
                            result.pooled_hit |= event.pooled_hit;
                            if (event.pooled_hit) result.pooled_source_tier = event.pooled_source_tier;
                            if (event.finished())
                            {
                                ASSERT_TRUE(event.error.empty()) << event.error;
                                ASSERT_EQ(result.finish, ServingFinishReason::None);
                                result.finish = event.finish;
                            }
                        }
                    }
                    ASSERT_TRUE(runner_->servingBatchIdle());
                    ASSERT_EQ(out.size(), requests.size());
                    for (const auto &request : requests)
                    {
                        EXPECT_NE(out.at(request.id).finish, ServingFinishReason::None);
                        EXPECT_FALSE(recorder.requests.at(request.id).first_logits.empty());
                    }
                };

                // Keep the anchors independent from each other and the churn.
                // The first prompt spans two production chunks; the final
                // prompt ends inside a block even though it crosses a chunk.
                const std::vector<ServingBatchRequest> cold{
                    makeRequest(101, 2 * chunk, 3, 0.7f, 912, 10),
                    makeRequest(102, 6, 3, 0.7f, 913, 20),
                    makeRequest(103, chunk + 5, 3, 0.7f, 914, 30),
                };
                auto serial_trace = std::make_shared<PackedBoundaryRecorder>();
                runner_->setServingTraceRecorder(serial_trace);
                clearStore();
                ASSERT_TRUE(runner_->beginServingBatch(capacity)) << runner_->lastError();
                std::map<std::uint64_t, Outcome> cold_results;
                ASSERT_NO_FATAL_FAILURE(run(cold, false, cold_results, *serial_trace));
                runner_->endServingBatch();

                for (const auto &anchor : cold)
                {
                    // Separate session (and cold record directory ownership):
                    // more than S distinct requests churn through the slots
                    // before publishing this anchor. Then admit a warm repeat
                    // with unrelated live peers under the same sampler law.
                    auto warm_trace = std::make_shared<PackedBoundaryRecorder>();
                    runner_->setServingTraceRecorder(warm_trace);
                    clearStore();
                    ASSERT_TRUE(runner_->beginServingBatch(capacity)) << runner_->lastError();
                    std::vector<ServingBatchRequest> replacements;
                    for (int peer = 0; peer <= capacity; ++peer)
                        replacements.push_back(makeRequest(200 + peer, chunk + peer + 8, 2,
                            0.7f, 723 + peer, 90 + peer));
                    std::map<std::uint64_t, Outcome> churn;
                    ASSERT_NO_FATAL_FAILURE(run(replacements, true, churn, *warm_trace));

                    std::map<std::uint64_t, Outcome> seed;
                    ASSERT_NO_FATAL_FAILURE(run({anchor}, false, seed, *warm_trace));
                    ASSERT_FALSE(seed.at(anchor.id).pooled_hit);
                    auto repeat = anchor;
                    repeat.id += 1000;
                    std::vector<ServingBatchRequest> warm{repeat};
                    for (int peer = 1; peer < capacity; ++peer)
                        warm.push_back(makeRequest(300 + peer, chunk + peer + 16, 3,
                            0.7f, 881 + peer, 500 + peer));
                    std::map<std::uint64_t, Outcome> results;
                    ASSERT_NO_FATAL_FAILURE(run(warm, true, results, *warm_trace));
                    runner_->endServingBatch();

                    const auto &result = results.at(repeat.id);
                    ASSERT_TRUE(result.pooled_hit);
                    // D1 custody (reviewer finding 3): while backing headroom
                    // exists the warm boundary is served from the retained
                    // immutable backing ("ram"); 24h is a minimum lifetime,
                    // NOT a mandatory write-through. The disk-tier path is
                    // exercised by the device-free pressure/eviction
                    // regressions and the per-request I/O counters.
                    EXPECT_EQ(result.pooled_source_tier, "ram");
                    const auto last = anchor.prompt.size() - 1;
                    EXPECT_EQ(result.cached_prompt_tokens, static_cast<int>(terminal_enabled ? last + 1 : last));
                    EXPECT_EQ(result.tokens, cold_results.at(anchor.id).tokens);
                    EXPECT_EQ(result.finish, cold_results.at(anchor.id).finish);
                    const auto &prior = serial_trace->requests.at(anchor.id);
                    const auto &hit = warm_trace->requests.at(repeat.id);
                    EXPECT_EQ(prior.restored, 0u);
                    EXPECT_EQ(prior.prompt_forwards.front().first, 0u);
                    if (terminal_enabled)
                    {
                        EXPECT_TRUE(hit.prompt_forwards.empty());
                        EXPECT_EQ(hit.restored, anchor.prompt.size());
                    }
                    else
                    {
                        ASSERT_EQ(hit.prompt_forwards.size(), 1u);
                        EXPECT_EQ(hit.prompt_forwards.front(), std::make_pair(last, std::size_t{1}));
                    }
                    ASSERT_EQ(hit.first_logits.size(), prior.first_logits.size());
                    EXPECT_EQ(std::memcmp(hit.first_logits.data(), prior.first_logits.data(),
                        hit.first_logits.size() * sizeof(float)), 0) << "first logits at prompt size " << anchor.prompt.size();
                }
                runner_->setServingTraceRecorder(nullptr);
            }
        }

        TEST_F(PooledCPUBatching, PackedWarmBoundaryMatchesIndependentColdBytesAtOneAndThreeSeats)
        {
            checkTerminalBoundary(true);
        }

        class PooledCPUBatchingTerminalOff : public PooledCPUBatching
        {
            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatching::adjust(config);
                config.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::Off;
            }
        };

        TEST_F(PooledCPUBatchingTerminalOff, KVOnlyHitForwardsExactlyOnePromptRow)
        {
            checkTerminalBoundary(false);
        }
    } // namespace

    TEST_F(ContinuousBatchingCPU, SoloServingMatchesScalarGeneration)
    {
        auto greedy = makeRequest(1, 12, 16, 0.0f, 1), sampled = makeRequest(2, 150, 16, 0.8f, 7);
        greedy.record_logit_digests = sampled.record_logit_digests = true;
        const std::map<std::uint64_t, Outcome> served{{1, solo(greedy)}, {2, solo(sampled)}};
        expectSameAs(served, scalarReference({greedy, sampled}), "scalar oracle");
    }

    TEST_F(ContinuousBatchingCPU, LogitsBytesAreIndependentOfBatchComposition)
    {
        // Serial-row byte equivalence: the exact logits behind every decision
        // of request A are identical alone, with a co-prefilling request, with
        // a request entering mid-decode and at full capacity.
        auto a = makeRequest(1, 37, 24, 0.0f, 1);
        a.record_logit_digests = true;
        const auto alone = solo(a);
        ASSERT_EQ(alone.logit_digests.size(), alone.tokens.size());

        const auto b = makeRequest(2, 150, 30, 0.7f, 5);  // long prompt: 3 chunks
        const auto c = makeRequest(3, 12, 30, 0.0f, 1);
        const auto d = makeRequest(4, 70, 30, 0.9f, 9);
        const std::vector<std::pair<const char *, std::map<int, std::vector<ServingBatchRequest>>>> compositions = {
            {"co-prefill", {{0, {a, b}}}},
            {"enters mid-decode", {{0, {a}}, {4, {c}}}},
            {"full capacity, staggered", {{0, {b, a}}, {2, {c}}, {5, {d}}}},
        };
        for (const auto &[name, entries] : compositions)
        {
            const auto outcome = run(entries).at(1);
            EXPECT_EQ(outcome.tokens, alone.tokens) << name;
            EXPECT_EQ(outcome.logit_digests, alone.logit_digests) << name;
        }
    }

    TEST_F(ContinuousBatchingCPU, StopTokenIsReturnedAndRetiresOnlyItsRequest)
    {
        // Choose a stop token the greedy request actually produces, so its
        // stream must end with (and include) the first occurrence.
        const auto base = makeRequest(1, 14, 24, 0.0f, 1);
        const auto free_run = solo(base);
        ASSERT_GE(free_run.tokens.size(), 6u);
        const int32_t stop = free_run.tokens[5];
        const auto first = std::find(free_run.tokens.begin(), free_run.tokens.end(), stop);
        const std::vector<int32_t> expected(free_run.tokens.begin(), first + 1);

        auto stopping = base;
        stopping.stop_tokens = {stop};
        auto other = makeRequest(2, 30, 24, 0.0f, 1);
        const auto other_solo = solo(other);

        const auto batched = run({{0, {stopping, other}}});
        EXPECT_EQ(batched.at(1).finish, ServingFinishReason::Stop);
        EXPECT_EQ(batched.at(1).tokens, expected);
        // The co-resident request is unaffected by the other row's stop.
        EXPECT_EQ(batched.at(2).finish, ServingFinishReason::Length);
        EXPECT_EQ(batched.at(2).tokens, other_solo.tokens);
    }

    TEST_F(ContinuousBatchingCPU, AContinuesBFinishesCEntersAndAllMatchSolo)
    {
        const auto a = makeRequest(1, 9, 40, 0.0f, 1);   // long, greedy
        const auto b = makeRequest(2, 21, 6, 0.0f, 1);   // short: finishes early
        const auto c = makeRequest(3, 150, 12, 0.0f, 1); // enters later; 3 prompt chunks
        const auto d = makeRequest(4, 33, 30, 0.8f, 7);  // seeded stochastic

        std::map<std::uint64_t, Outcome> reference;
        for (const auto &request : {a, b, c, d})
            reference[request.id] = solo(request);

        // A, B, D start together; C arrives at step 3 and waits for nothing:
        // a slot is free (capacity 4), then B retires while A and D continue.
        const auto batched = run({{0, {a, b, d}}, {3, {c}}});
        for (const auto &request : {a, b, c, d})
        {
            const auto &got = batched.at(request.id);
            EXPECT_EQ(got.tokens, reference.at(request.id).tokens) << "request " << request.id;
            EXPECT_EQ(got.finish, reference.at(request.id).finish) << "request " << request.id;
        }
        // Shared execution: C entered while A was still decoding, and A was
        // still running after B finished.
        EXPECT_LT(batched.at(3).first_token_step, batched.at(1).finished_at_step);
        EXPECT_LT(batched.at(2).finished_at_step, batched.at(1).finished_at_step);
    }

    TEST_F(ContinuousBatchingCPU, NewRequestTakesARetiredSlotAtFullCapacity)
    {
        // Five requests on four slots: E enters only after one retires, in the
        // compacted slot, and still matches its solo stream.
        std::vector<ServingBatchRequest> first;
        for (std::uint64_t id = 1; id <= 4; ++id)
            first.push_back(makeRequest(id, 7 + static_cast<int>(id), id == 2 ? 3 : 20, 0.0f, 1));
        const auto e = makeRequest(5, 13, 10, 0.7f, 11);
        const auto e_solo = solo(e);
        const auto two_solo = solo(first[1]);
        const auto four_solo = solo(first[3]);

        const auto batched = run({{0, first}, {1, {e}}});
        EXPECT_EQ(batched.at(5).tokens, e_solo.tokens);
        EXPECT_EQ(batched.at(2).tokens, two_solo.tokens);
        EXPECT_EQ(batched.at(4).tokens, four_solo.tokens);
        EXPECT_GT(batched.at(5).first_token_step, batched.at(2).finished_at_step - 1);
        EXPECT_LT(batched.at(5).first_token_step, batched.at(1).finished_at_step);
    }

    /**
     * The session queues the same fixed waiting depth the HTTP layer admits:
     * with every seat busy, 32 more requests wait and the next is refused.
     * Every accepted request then finishes.
     */
    TEST_F(ContinuousBatchingCPU, SessionQueuesTheServerWaitingDepth)
    {
        ASSERT_TRUE(runner_->beginServingBatch(kCapacity)) << runner_->lastError();
        const int accepted = kCapacity + kServingWaitingRequests;
        for (int id = 1; id <= accepted; ++id)
            EXPECT_TRUE(runner_->submitServingRequest(makeRequest(static_cast<std::uint64_t>(id), 4, 1, 0.0f, 1)))
                << "request " << id << " of " << accepted;
        EXPECT_FALSE(runner_->submitServingRequest(makeRequest(static_cast<std::uint64_t>(accepted + 1), 4, 1, 0.0f, 1)))
            << "beyond N running and the waiting depth the session refuses";
        int finished = 0;
        for (int step = 0; step < 400 && !runner_->servingBatchIdle(); ++step)
            for (const auto &event : runner_->stepServingBatch())
                if (event.finished())
                {
                    EXPECT_EQ(event.finish, ServingFinishReason::Length) << event.error;
                    ++finished;
                }
        runner_->endServingBatch();
        EXPECT_EQ(finished, accepted);
    }

    TEST_F(ContinuousBatchingCPU, CancellationRetiresOnlyThatRequest)
    {
        const auto a = makeRequest(1, 10, 24, 0.0f, 1);
        const auto b = makeRequest(2, 10, 24, 0.0f, 1);
        const auto a_solo = solo(a);
        const auto batched = run({{0, {a, b}}}, {{4, 2}});
        EXPECT_EQ(batched.at(2).finish, ServingFinishReason::Cancelled);
        EXPECT_LT(batched.at(2).tokens.size(), 24u);
        EXPECT_EQ(batched.at(1).tokens, a_solo.tokens);
    }
    TEST_F(ContinuousBatchingCPU, PacedGrantsAndForcedTokensMatchScalarPath)
    {
        auto paced = makeRequest(1, 11, 64, 0.0f, 1);
        constexpr int32_t kForced = 151644;

        // Batched: the paced request blocks between grants while another
        // request keeps decoding beside it.
        paced.paced = true;
        const auto other = makeRequest(2, 17, 30, 0.0f, 1);
        const auto other_solo = solo(other);
        ASSERT_TRUE(runner_->beginServingBatch(kCapacity));
        ASSERT_TRUE(runner_->submitServingRequest(paced));
        ASSERT_TRUE(runner_->submitServingRequest(other));
        runner_->grantServingTokens(1, 3);
        std::vector<int32_t> got, other_got;
        auto pump = [&](int steps) {
            for (int i = 0; i < steps; ++i)
                for (const auto &event : runner_->stepServingBatch())
                {
                    auto &sink = event.id == 1 ? got : other_got;
                    sink.insert(sink.end(), event.tokens.begin(), event.tokens.end());
                }
        };
        pump(8);
        EXPECT_EQ(got.size(), 3u) << "paced request must block after its grant";
        runner_->forceServingToken(1, kForced);
        pump(2);
        EXPECT_EQ(got.size(), 4u);
        runner_->grantServingTokens(1, 4);
        pump(40);
        runner_->cancelServingRequest(1);
        pump(1);
        runner_->endServingBatch();
        EXPECT_EQ(other_got, other_solo.tokens);

        // Scalar path: 3 sampled tokens, one forced token, 4 more.
        ASSERT_EQ(scalarReference({}).size(), 0u);
        runner_->setSamplingParams(paced.sampling);
        ASSERT_TRUE(runner_->prefill(paced.prompt)) << runner_->lastError();
        std::vector<int32_t> scalar;
        for (int i = 0; i < 8; ++i)
        {
            const auto step = i == 3 ? runner_->forceDecodeToken(kForced) : runner_->decodeStep();
            ASSERT_TRUE(step.error.empty()) << step.error;
            scalar.insert(scalar.end(), step.tokens.begin(), step.tokens.end());
        }
        EXPECT_EQ(got, scalar);
    }
} // namespace llaminar2::test

namespace llaminar2::test
{
    /** Resident cancellation is replayed through production retirement and slot replacement. */
    TEST_F(ContinuousBatchingCPU, RecordedResidentCancellationReplaysExactly)
    {
        ServingStepTrace trace;
        trace.context = 1024;
        trace.vocab = runner_->vocabSize();
        trace.capacity = 2;
        // The replay must chunk prefill exactly as the recording did.
        trace.chunk = runner_->config().prefill_max_bucket_size.value_or(kDefaultPrefillGraphMaxBucketSize);
        auto submit = [&](int step, ServingBatchRequest request) {
            ServingStepTrace::Command command;
            command.kind = ServingStepTrace::Command::Kind::Submit;
            command.step = step;
            command.id = request.id;
            command.request = std::move(request);
            trace.commands.push_back(std::move(command));
        };
        submit(0, makeRequest(1, 9, 20, 0.0f, 1));
        submit(0, makeRequest(2, 70, 20, 0.0f, 1));
        ServingStepTrace::Command cancel;
        cancel.kind = ServingStepTrace::Command::Kind::Cancel;
        cancel.step = 1;
        cancel.id = 2;
        trace.commands.push_back(cancel);
        submit(1, makeRequest(3, 12, 4, 0.0f, 1));
        runner_->setServingTraceRecorder(std::make_shared<ServingStepTraceRecorder>(trace));
        ASSERT_TRUE(runner_->beginServingBatch(trace.capacity)) << runner_->lastError();
        bool saw_cancel = false;
        bool a_finished = false;
        bool replacement_before_a_finished = false;
        for (int step = 0; step < 100; ++step)
        {
            for (const auto &command : trace.commands)
            {
                if (command.step != step) continue;
                if (command.kind == ServingStepTrace::Command::Kind::Submit)
                    ASSERT_TRUE(runner_->submitServingRequest(command.request)) << runner_->lastError();
                else
                    runner_->cancelServingRequest(command.id);
            }
            const auto events = runner_->stepServingBatch();
            if (trace.admissions.size() == 3 && !a_finished)
                replacement_before_a_finished = true;
            for (const auto &event : events)
            {
                if (event.id == 2 && event.finish == ServingFinishReason::Cancelled) saw_cancel = true;
                if (event.id == 1 && event.finished()) a_finished = true;
            }
            if (step >= 1 && runner_->servingBatchIdle()) break;
        }
        EXPECT_TRUE(runner_->servingBatchIdle());
        runner_->endServingBatch();
        runner_->setServingTraceRecorder(nullptr);
        ASSERT_EQ(trace.admissions.size(), 3u);
        EXPECT_EQ(trace.admissions[1].id, 2u);
        EXPECT_EQ(trace.admissions[2].id, 3u);
        EXPECT_EQ(trace.admissions[1].slot, trace.admissions[2].slot);
        EXPECT_TRUE(saw_cancel);
        EXPECT_TRUE(a_finished);
        EXPECT_TRUE(replacement_before_a_finished);
        EXPECT_EQ(ServingStepTraceReplayer::replay(trace), "");
    }

    /**
     * Records the production serving session on the real model for the
     * device-free recorded-input replay (V2_Unit_ServingStepReplay) and
     * replays the recording at once through a fresh ServingSession. With
     * LLAMINAR_CB_RECORD_TRACE=<path> the full-vocabulary trace is written
     * there as diagnostic evidence; the legacy top-K fixture is not replaced.
     */
    TEST_F(ContinuousBatchingCPU, RecordedServingTraceReplaysExactly)
    {
        ServingStepTrace trace;
        trace.coverage = ServingStepTrace::LogitCoverage::FullVocabulary;
        trace.context = 1024;
        trace.vocab = runner_->vocabSize();
        trace.capacity = 3;
        // The replay must chunk prefill exactly as the recording did.
        trace.chunk = runner_->config().prefill_max_bucket_size.value_or(kDefaultPrefillGraphMaxBucketSize);
        runner_->setServingTraceRecorder(std::make_shared<ServingStepTraceRecorder>(trace));

        auto submit = [&](int step, ServingBatchRequest request) {
            ServingStepTrace::Command c;
            c.kind = ServingStepTrace::Command::Kind::Submit;
            c.step = step;
            c.id = request.id;
            c.request = std::move(request);
            trace.commands.push_back(std::move(c));
        };
        auto command = [&](ServingStepTrace::Command::Kind kind, int step, std::uint64_t id, int value = 0) {
            ServingStepTrace::Command c;
            c.kind = kind;
            c.step = step;
            c.id = id;
            c.value = value;
            trace.commands.push_back(c);
        };
        auto a = makeRequest(1, 9, 14, 0.0f, 1);   // greedy, unpaced
        auto b = makeRequest(2, 70, 10, 0.8f, 7);  // history-dependent nucleus sampling
        b.sampling.top_k = 0;
        b.sampling.top_p = 0.91f;
        b.sampling.presence_penalty = 0.3f;
        b.sampling.frequency_penalty = 0.2f;
        b.sampling.repetition_penalty = 1.1f;
        auto c = makeRequest(3, 21, 6, 0.0f, 1);   // greedy, paced with grants + forced token
        c.paced = true;
        auto d = makeRequest(4, 12, 8, 0.9f, 0);   // entropy seed resolved at admission
        d.sampling.top_k = 20;
        auto e = makeRequest(5, 30, 30, 0.0f, 1);  // queued, cancelled before entering
        submit(0, a);
        submit(0, b);
        submit(0, c);
        command(ServingStepTrace::Command::Kind::Grant, 1, 3, 2);
        submit(2, e);
        submit(3, d);
        command(ServingStepTrace::Command::Kind::Force, 4, 3, 42);
        command(ServingStepTrace::Command::Kind::Grant, 5, 3, 4);
        command(ServingStepTrace::Command::Kind::Cancel, 7, 5);

        ASSERT_TRUE(runner_->beginServingBatch(trace.capacity)) << runner_->lastError();
        int last_command_step = 0;
        for (const auto &cmd : trace.commands)
            last_command_step = std::max(last_command_step, cmd.step);
        for (int step = 0; step < 200; ++step)
        {
            for (const auto &cmd : trace.commands)
            {
                if (cmd.step != step)
                    continue;
                switch (cmd.kind)
                {
                case ServingStepTrace::Command::Kind::Submit:
                    ASSERT_TRUE(runner_->submitServingRequest(cmd.request)) << runner_->lastError();
                    break;
                case ServingStepTrace::Command::Kind::Grant: runner_->grantServingTokens(cmd.id, cmd.value); break;
                case ServingStepTrace::Command::Kind::Force: runner_->forceServingToken(cmd.id, cmd.value); break;
                case ServingStepTrace::Command::Kind::Cancel: runner_->cancelServingRequest(cmd.id); break;
                }
            }
            (void)runner_->stepServingBatch();
            if (step >= last_command_step && runner_->servingBatchIdle())
                break;
        }
        EXPECT_TRUE(runner_->servingBatchIdle()) << "recording must finish before teardown clears the session";
        runner_->endServingBatch();
        runner_->setServingTraceRecorder(nullptr);

        ASSERT_TRUE(runner_->servingBatchIdle());
        EXPECT_EQ(trace.admissions.size(), 4u) << "E is cancelled while queued";
        EXPECT_NE(trace.admissions.back().seed, 0u) << "entropy seed is resolved and recorded";
        EXPECT_EQ(ServingStepTraceReplayer::replay(trace), "");
        if (const char *path = std::getenv("LLAMINAR_CB_RECORD_TRACE"); path && *path)
        {
            trace.write(path);
            const auto stored = ServingStepTrace::read(path);
            ASSERT_EQ(stored.commands.size(), trace.commands.size());
            for (std::size_t i = 0; i < stored.commands.size(); ++i)
                EXPECT_EQ(stored.commands[i].request.sampling, trace.commands[i].request.sampling);
            EXPECT_EQ(ServingStepTraceReplayer::replay(stored), "");
        }
    }
} // namespace llaminar2::test

namespace llaminar2::test
{
    namespace
    {
        /**
         * @brief Hybrid model (recurrent GDN + attention layers) served on the paged KV pool.
         *
         * The pool holds the attention layers and the serving recurrent bank
         * holds each seat's recurrent state. The oracle is the same model and
         * codec on the scalar path over a hybrid ring cache.
         */
        class PooledCPUBatchingHybrid : public ContinuousBatchingCPU
        {
        protected:
            virtual const char *codec() const = 0;
            std::string defaultModel() const override { return "models/Qwen3.5-4B-Q8_0.gguf"; }
            const char *modelOverrideVariable() const override { return "LLAMINAR_CB_HYBRID_TEST_MODEL"; }
            void adjust(OrchestrationConfig &config) const override
            {
                config.mtp.enabled = false; // as --no-mtp; PooledCPUBatchingMTP runs with it
                config.mtp_activation_policy = MTPActivationPolicy::Disabled;
                config.kv_cache_precision = codec();
                // Explicit page/chunk geometry and pool budget, as in PooledCPUBatching.
                config.prefix_cache.block_size = 16;
                config.prefill_max_bucket_size = 64;
                config.prefix_cache.ram_budget_bytes = 1024ull * 1024ull * 1024ull;
                config.prefix_cache.ram_budget_authored = true;
                config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
            }

            /** @brief Admission order of a session: seat and step of every admitted request. */
            class SeatRecorder final : public IServingTraceRecorder
            {
            public:
                struct Admission
                {
                    int slot = -1;
                    int step = -1;
                };
                void admitted(const ServingBatchRequest &request, int slot, int) override
                {
                    admissions[request.id] = {slot, steps};
                }
                void forwarded(const std::vector<int> &, const std::vector<std::vector<int>> &,
                               const std::vector<const float *> &, int) override {}
                void stepped(const std::vector<ServingBatchEvent> &) override { ++steps; }
                std::map<std::uint64_t, Admission> admissions;
                int steps = 0;
            };

            /** @brief Prefill over several chunks, decode beside a peer, and seat reuse while a peer lives. */
            void runHybridPoolContract()
            {
                auto a = makeRequest(1, 9, 16, 0.0f, 1);
                auto b = makeRequest(2, 21, 4, 0.0f, 1);
                auto c = makeRequest(3, 150, 6, 0.8f, 5); // three prompt chunks, stochastic
                for (auto *r : {&a, &b, &c})
                    r->record_logit_digests = true;
                std::map<std::uint64_t, Outcome> solo_pool;
                for (const auto &request : {a, b, c})
                    solo_pool[request.id] = solo(request);
                for (const auto &[id, outcome] : solo_pool)
                {
                    ASSERT_EQ(outcome.logit_digests.size(), outcome.tokens.size()) << "request " << id;
                    ASSERT_FALSE(outcome.tokens.empty()) << "request " << id;
                    // Owner proof: only the pooled slot owner admits a request
                    // with a source tier ("-" for a miss); the ring rows never do.
                    EXPECT_EQ(outcome.pooled_source_tier, "-") << "request " << id << " did not run on the pool";
                }

                // Two seats: A and B fill them, C waits and takes B's retired
                // seat while A is still decoding. Every request's bytes equal
                // its solo run on the pool.
                const std::map<int, std::vector<ServingBatchRequest>> together{{0, {a, b}}, {3, {c}}};
                auto seats = std::make_shared<SeatRecorder>();
                runner_->setServingTraceRecorder(seats);
                const auto composed = run(together, {}, 2);
                runner_->setServingTraceRecorder(nullptr);
                expectSameAs(composed, solo_pool, "pool, composed");
                ASSERT_EQ(seats->admissions.size(), 3u);
                const auto &seat_b = seats->admissions.at(b.id);
                const auto &seat_c = seats->admissions.at(c.id);
                EXPECT_EQ(seat_c.slot, seat_b.slot) << "C must reuse B's retired seat";
                EXPECT_NE(seat_c.slot, seats->admissions.at(a.id).slot);
                EXPECT_GT(seat_c.step, composed.at(b.id).finished_at_step) << "C entered before B retired";
                EXPECT_LT(seat_c.step, composed.at(a.id).finished_at_step) << "A must still be live when C enters";
                for (const auto &[id, outcome] : composed)
                    EXPECT_EQ(outcome.pooled_source_tier, "-") << "request " << id << " did not run on the pool";

                expectSameAs(scalarReference({a, b, c}), solo_pool, "ring oracle");
            }
        };

        class PooledCPUBatchingHybridFP32 : public PooledCPUBatchingHybrid
        {
        protected:
            const char *codec() const override { return "fp32"; }
        };

        class PooledCPUBatchingHybridQ16 : public PooledCPUBatchingHybrid
        {
        protected:
            const char *codec() const override { return "q16_1"; }
        };

        /**
         * @brief Routed-expert (MoE) model served on the paged KV pool.
         *
         * The only registered MoE family besides Qwen4exp is qwen35moe, which
         * is hybrid: GDN recurrent layers, full-attention layers and routed
         * plus shared experts. The pool holds the attention layers, the
         * serving recurrent bank the recurrent state, and every expert is
         * resident on the one participant.
         */
        class PooledCPUBatchingMoE : public PooledCPUBatchingHybrid
        {
        protected:
            std::string defaultModel() const override { return "models/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf"; }
            const char *modelOverrideVariable() const override { return "LLAMINAR_CB_MOE_TEST_MODEL"; }

            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatchingHybrid::adjust(config);
                // The 35B weights dominate the host; the pool needs only one
                // full-context request (10 attention layers, about 40 MB at
                // fp32 for 1024 tokens) plus these short requests.
                config.prefix_cache.ram_budget_bytes = 64ull * 1024ull * 1024ull;
            }

            void SetUp() override
            {
                // Grouped MoE rows publish a seq_len-tagged counter in the
                // "prefill" domain (the CPU grouped decode-equivalent route).
                setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
                setenv("LLAMINAR_PERF_STATS_FILTER", "prefill", 1);
                PerfStatsCollector::reloadConfigurationFromEnvironment();
                PooledCPUBatchingHybrid::SetUp();
            }

            void TearDown() override
            {
                unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
                unsetenv("LLAMINAR_PERF_STATS_FILTER");
                PerfStatsCollector::reloadConfigurationFromEnvironment();
                PerfStatsCollector::reset();
                PooledCPUBatchingHybrid::TearDown();
            }

            /** @brief seq_len tags of grouped CPU MoE rows recorded since the last reset. */
            static std::set<std::string> groupedMoERowWidths()
            {
                std::set<std::string> widths;
                for (const auto &record : PerfStatsCollector::snapshot({"prefill"}))
                    if (record.kind == PerfStatRecord::Kind::Counter &&
                        record.name == "moe_routed_grouped_decode_equivalent_prefill_rows")
                        if (const auto it = record.tags.find("seq_len"); it != record.tags.end())
                            widths.insert(it->second);
                return widths;
            }

            /**
             * @brief Solo, grouped (four seats), seat reuse (two seats) and
             *        driver-paced residency maintenance give each request the
             *        same bytes; the scalar ring path gives the same greedy tokens.
             */
            void runMoEPoolContract()
            {
                ASSERT_EQ(runner_->config().moe_rebalance.mode, MoERebalanceRuntimeMode::Dynamic)
                    << "the production default residency maintenance is dynamic";
                auto a = makeRequest(1, 9, 12, 0.0f, 1);
                auto b = makeRequest(2, 21, 4, 0.0f, 1);
                auto c = makeRequest(3, 150, 6, 0.8f, 5); // three prompt chunks, stochastic
                auto d = makeRequest(4, 70, 8, 0.9f, 9);  // two prompt chunks, stochastic
                for (auto *r : {&a, &b, &c, &d})
                    r->record_logit_digests = true;

                // Alone on the pool, without maintenance calls.
                PerfStatsCollector::reset();
                std::map<std::uint64_t, Outcome> solo_pool;
                for (const auto &request : {a, b, c, d})
                    solo_pool[request.id] = solo(request);
                for (const auto &[id, outcome] : solo_pool)
                {
                    ASSERT_EQ(outcome.logit_digests.size(), outcome.tokens.size()) << "request " << id;
                    ASSERT_FALSE(outcome.tokens.empty()) << "request " << id;
                    EXPECT_EQ(outcome.pooled_source_tier, "-") << "request " << id << " did not run on the pool";
                }
                // Prompt chunks are 9, 21, 64, 22, 64 and 6 rows: no solo forward
                // has two to four MoE rows.
                for (const char *width : {"2", "3", "4"})
                    EXPECT_EQ(groupedMoERowWidths().count(width), 0u) << "solo run grouped " << width << " rows";

                // Grouped: A, B and D decode together at four seats, with the
                // HTTP driver's per-step residency maintenance. Placement is
                // instance state: no movement epoch is published.
                const auto epoch_before = runner_->moeRuntimeMovementEpoch();
                PerfStatsCollector::reset();
                // Economy evidence (not a gate): the same three requests alone
                // one after another, then together.
                using Clock = std::chrono::steady_clock;
                const auto solo_begin = Clock::now();
                for (const auto &request : {a, b, d})
                    (void)solo(request);
                const double solo_seconds = std::chrono::duration<double>(Clock::now() - solo_begin).count();
                PerfStatsCollector::reset();
                const auto grouped_begin = Clock::now();
                const auto grouped = run({{0, {a, b, d}}}, {}, kCapacity);
                const double grouped_seconds =
                    std::chrono::duration<double>(Clock::now() - grouped_begin).count();
                RecordProperty("solo_abd_seconds", std::to_string(solo_seconds));
                RecordProperty("grouped_abd_seconds", std::to_string(grouped_seconds));
                std::cout << "[MoE economy] A,B,D (" << a.max_new_tokens + b.max_new_tokens + d.max_new_tokens
                          << " tokens): alone in sequence " << solo_seconds << " s, grouped " << grouped_seconds
                          << " s" << std::endl;
                const auto grouped_widths = groupedMoERowWidths();
                EXPECT_TRUE(grouped_widths.count("2") || grouped_widths.count("3"))
                    << "no grouped CPU MoE decode rows ran";
                std::map<std::uint64_t, Outcome> solo_abd;
                for (const auto &request : {a, b, d})
                    solo_abd[request.id] = solo_pool.at(request.id);
                expectSameAs(grouped, solo_abd, "pool, grouped at four seats");
                for (const auto &[id, outcome] : grouped)
                    EXPECT_EQ(outcome.pooled_source_tier, "-") << "request " << id << " did not run on the pool";

                // Two seats: A and B fill them, C waits and takes B's retired
                // seat while A is still decoding.
                auto seats = std::make_shared<SeatRecorder>();
                runner_->setServingTraceRecorder(seats);
                const auto composed = run({{0, {a, b}}, {3, {c}}}, {}, 2);
                runner_->setServingTraceRecorder(nullptr);
                EXPECT_EQ(runner_->moeRuntimeMovementEpoch(), epoch_before)
                    << "serving steps moved an expert on a single participant";
                std::map<std::uint64_t, Outcome> solo_abc;
                for (const auto &request : {a, b, c})
                    solo_abc[request.id] = solo_pool.at(request.id);
                expectSameAs(composed, solo_abc, "pool, seat reuse");
                ASSERT_EQ(seats->admissions.size(), 3u);
                const auto &seat_b = seats->admissions.at(b.id);
                const auto &seat_c = seats->admissions.at(c.id);
                EXPECT_EQ(seat_c.slot, seat_b.slot) << "C must reuse B's retired seat";
                EXPECT_NE(seat_c.slot, seats->admissions.at(a.id).slot);
                EXPECT_GT(seat_c.step, composed.at(b.id).finished_at_step) << "C entered before B retired";
                EXPECT_LT(seat_c.step, composed.at(a.id).finished_at_step) << "A must still be live when C enters";

                std::map<std::uint64_t, Outcome> solo_ab;
                for (const auto &request : {a, b})
                    solo_ab[request.id] = solo_pool.at(request.id);
                expectSameAs(scalarReference({a, b}), solo_ab, "ring oracle");
            }
        };

        /**
         * @brief Prefix reuse of a hybrid (or routed-expert hybrid) model on the pool.
         *
         * Every hit restores attention pages and the complete recurrent state
         * of one saved boundary. The oracle is each request alone in a fresh
         * session, and the same requests with the prefix cache off, so neither
         * the extra checkpoint split nor a restored state may change a byte.
         */
        template <class Base, bool kQ16, bool kDisk>
        class PooledPrefix : public Base
        {
        protected:
            const char *codec() const override { return kQ16 ? "q16_1" : "fp32"; }
            bool prefixCache() const override { return true; }
            /** @brief Boundary at the last page end of a 150-token prompt with pages of 16. */
            virtual int pageEnd() const { return 144; }
            /** @brief A pool that has room for about two recurrent images. */
            virtual std::size_t smallPoolMB() const { return 320; }
            void adjust(OrchestrationConfig &config) const override
            {
                Base::adjust(config);
                // RAM: room for every record's images. Disk: about two images,
                // so a third prompt moves the oldest idle prefix down.
                config.prefix_cache.ram_budget_bytes = (kDisk ? smallPoolMB() : std::size_t{2048}) << 20;
                config.prefix_cache.storage_mode =
                    kDisk ? PrefixCacheStorageMode::Tiered : PrefixCacheStorageMode::Ram;
                config.prefix_cache.disk_budget_bytes = 2ull << 30;
            }

            static ServingBatchRequest branch(std::uint64_t id, const ServingBatchRequest &source,
                                              int shared, int length, float temperature, unsigned int seed)
            {
                auto request = makeRequest(id, length, 5, temperature, seed);
                std::copy_n(source.prompt.begin(), shared, request.prompt.begin());
                request.record_logit_digests = true;
                return request;
            }

            void expectCold(const std::map<std::uint64_t, Outcome> &got,
                            const std::vector<ServingBatchRequest> &requests)
            {
                for (const auto &request : requests)
                {
                    const auto cold = this->solo(request);
                    ASSERT_EQ(cold.cached_prompt_tokens, 0);
                    ASSERT_EQ(cold.logit_digests.size(), cold.tokens.size());
                    ASSERT_FALSE(cold.tokens.empty());
                    const auto &warm = got.at(request.id);
                    EXPECT_EQ(warm.finish, cold.finish) << "request " << request.id;
                    EXPECT_EQ(warm.tokens, cold.tokens) << "request " << request.id;
                    EXPECT_EQ(warm.logit_digests, cold.logit_digests) << "request " << request.id;
                }
            }

            /** @brief The same requests on a pool that never saves or restores state. */
            void expectCacheOff(const std::map<std::uint64_t, Outcome> &got,
                                const std::vector<ServingBatchRequest> &requests)
            {
                auto config = this->runner_->config();
                this->runner_.reset(); // One model instance at a time.
                config.prefix_cache.enabled = false;
                this->runner_ = TestOrchestrationHelper::create(config);
                ASSERT_NE(this->runner_, nullptr);
                ASSERT_TRUE(this->runner_->initialize()) << this->runner_->lastError();
                for (const auto &request : requests)
                {
                    const auto off = this->solo(request);
                    EXPECT_FALSE(off.pooled_hit);
                    EXPECT_EQ(got.at(request.id).tokens, off.tokens) << "request " << request.id;
                    EXPECT_EQ(got.at(request.id).logit_digests, off.logit_digests) << "request " << request.id;
                }
            }

            void runRamContract()
            {
                auto a = makeRequest(1, 150, 6, 0.0f, 1); // Saved at its last page end and at 150.
                a.record_logit_digests = true;
                const auto duplicate = branch(2, a, 150, 150, 0.8f, 9);
                const auto next_turn = branch(3, a, 150, 190, 0.0f, 3);
                const auto question = branch(4, a, 147, 170, 0.8f, 4);
                const auto early = branch(5, a, 60, 100, 0.0f, 5);
                const auto again = branch(6, a, 150, 150, 0.9f, 6);
                const auto got = this->run({{0, {a, duplicate}}, {30, {next_turn, question}}, {60, {early, again}}});
                ASSERT_EQ(got.size(), 6u);
                const std::map<std::uint64_t, int> reused{{1, 0}, {2, 150}, {3, 150}, {4, pageEnd()}, {5, 0}, {6, 150}};
                for (const auto &[id, tokens] : reused)
                {
                    EXPECT_EQ(got.at(id).cached_prompt_tokens, tokens) << "request " << id;
                    EXPECT_EQ(got.at(id).pooled_source_tier, tokens ? "ram" : "-") << "request " << id;
                }
                const std::vector<ServingBatchRequest> all{a, duplicate, next_turn, question, early, again};
                expectCold(got, all);
                expectCacheOff(got, all);
                afterRamContract(got, all);
            }
            /** @brief Another oracle for the same requests. */
            virtual void afterRamContract(const std::map<std::uint64_t, Outcome> &, const std::vector<ServingBatchRequest> &) {}

            void runDiskContract()
            {
                auto a = makeRequest(1, 150, 4, 0.0f, 1);
                a.record_logit_digests = true;
                const auto b = branch(2, a, 0, 150, 0.0f, 2);
                const auto c = branch(3, a, 0, 100, 0.0f, 3);
                const auto question = branch(4, a, 147, 170, 0.8f, 4);
                // The states of A leave RAM for those of B and C only once they are on disk. Until
                // then a request goes without saving its own, so the first one just starts the write.
                const auto first = branch(5, a, 0, 150, 0.0f, 5);
                this->after_first_write_ = 40;
                const auto got = this->run({{0, {a}}, {20, {first}}, {40, {b}}, {60, {c}}, {80, {question}}}, {}, 4);
                this->after_first_write_ = 0;
                ASSERT_EQ(got.size(), 5u);
                EXPECT_EQ(got.at(4).pooled_source_tier, "disk");
                EXPECT_EQ(got.at(4).cached_prompt_tokens, pageEnd());

                // A new session opens the store as a restarted server does.
                const auto again = this->run({{0, {question}}}, {}, kCapacity, Store::Kept);
                EXPECT_EQ(again.at(4).pooled_source_tier, "disk");
                EXPECT_GE(again.at(4).cached_prompt_tokens, pageEnd());
                EXPECT_EQ(again.at(4).logit_digests, got.at(4).logit_digests);

                expectCold(got, {a, first, b, c, question});
            }
        };

        class PooledCPUBatchingMoEFP32 : public PooledCPUBatchingMoE
        {
        protected:
            const char *codec() const override { return "fp32"; }
        };

        class PooledCPUBatchingMoEQ16 : public PooledCPUBatchingMoE
        {
        protected:
            const char *codec() const override { return "q16_1"; }
        };
    } // namespace

    /** @test Hybrid fp32 on the pool equals itself alone and the ring session, byte for byte. */
    TEST_F(PooledCPUBatchingHybridFP32, RecurrentSeatsAndAttentionPagesMatchSoloAndRing)
    {
        runHybridPoolContract();
    }

    /** @test The other codecs on the pool, same contract. */
    class PooledCPUBatchingHybridCodec : public PooledCPUBatchingHybrid, public ::testing::WithParamInterface<const char *>
    {
        const char *codec() const override { return GetParam(); }
    };
    TEST_P(PooledCPUBatchingHybridCodec, RecurrentSeatsAndAttentionPagesMatchSoloAndRing) { runHybridPoolContract(); }
    INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledCPUBatchingHybridCodec, ::testing::Values("fp16", "q8_1"),
        [](const auto &info) { return std::string(info.param); });

    /** @test Hybrid q16_1 (the CPU default codec) on the pool, same contract. */
    TEST_F(PooledCPUBatchingHybridQ16, RecurrentSeatsAndAttentionPagesMatchSoloAndRing)
    {
        runHybridPoolContract();
    }

    /** @brief Room for one full context of 512 tokens and little more. */
    class PooledCPUBatchingHybridTightPool : public PooledCPUBatchingHybridQ16
    {
        bool prefixCache() const override { return true; }
        void adjust(OrchestrationConfig &config) const override
        {
            PooledCPUBatchingHybridQ16::adjust(config);
            config.max_seq_len = 512;
            config.prefix_cache.ram_budget_bytes = 20ull << 20; // 32 pages are one context.
            config.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::Off;
            config.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
            config.prefix_cache.disk_budget_bytes = 2ull << 30;
        }
    };

    /** @test The attention pages of the youngest request move out and come back. Its
     * recurrent state stays in its seat, and both still belong together. */
    TEST_F(PooledCPUBatchingHybridTightPool, YoungestRequestsMoveOutAndFinishExactly)
    {
        checkOvercommittedPeaks({makeRequest(1, 230, 14, 0.0f, 1), makeRequest(2, 230, 14, 0.0f, 2),
                                    makeRequest(3, 200, 14, 0.8f, 3)}, Yields::MovesOut);
    }

    /** @brief First-decision logits of one prompt for each session chunk width, cache off. */
    template <class Base>
    class PooledChunkWidth : public Base
    {
    protected:
        bool prefixCache() const override { return false; }
        void adjust(OrchestrationConfig &config) const override
        {
            Base::adjust(config);
            config.kv_cache_precision = "fp32";
            config.prefix_cache.block_size = 16;
            config.prefill_max_bucket_size = 512;
            config.prefix_cache.ram_budget_bytes = 1ull << 30;
        }
        /** @brief A prompt may be split after any row, so no split may change a byte. */
        void sweep()
        {
            std::map<int, std::vector<std::uint64_t>> digests;
            auto config = this->runner_->config();
            for (const int width : {512, 192, 80, 64, 16})
            {
                this->runner_.reset();
                config.prefill_max_bucket_size = width;
                this->runner_ = TestOrchestrationHelper::create(config);
                ASSERT_TRUE(this->runner_ && this->runner_->initialize());
                auto request = makeRequest(1, 240, 3, 0.0f, 1);
                request.record_logit_digests = true;
                digests[width] = this->solo(request).logit_digests;
                ASSERT_EQ(digests[width].size(), 3u);
            }
            for (const auto &[width, bytes] : digests)
                EXPECT_EQ(bytes, digests.at(16)) << "chunk width " << width;
        }
    };
    using PooledCPUBatchingHybridChunkWidth = PooledChunkWidth<PooledCPUBatchingHybridFP32>;
    using PooledCPUBatchingMoEChunkWidth = PooledChunkWidth<PooledCPUBatchingMoEFP32>;
    using PooledCPUBatchingDenseChunkWidth = PooledChunkWidth<PooledCPUBatching>;
    TEST_F(PooledCPUBatchingHybridChunkWidth, PrefillBytesDoNotDependOnTheSplit) { sweep(); }
    TEST_F(PooledCPUBatchingMoEChunkWidth, PrefillBytesDoNotDependOnTheSplit) { sweep(); }
    TEST_F(PooledCPUBatchingDenseChunkWidth, PrefillBytesDoNotDependOnTheSplit) { sweep(); }

    /** @brief Hybrid prefix reuse at the server's default page and chunk sizes. */
    template <bool kQ16>
    class PooledHybridServerGeometry : public PooledPrefix<PooledCPUBatchingHybrid, kQ16, false>
    {
    protected:
        void adjust(OrchestrationConfig &config) const override
        {
            PooledPrefix<PooledCPUBatchingHybrid, kQ16, false>::adjust(config);
            config.prefix_cache.block_size = 64;
            config.prefill_max_bucket_size = 512;
        }
        /** @brief Wide steps: cold 256+13, warm 192 restored, then 64+13; cache off 269 at once. */
        void runWideChunkContract()
        {
            auto first = makeRequest(1, 240, 6, 0.0f, 1);
            first.record_logit_digests = true;
            const auto next = this->branch(2, first, 230, 269, 0.0f, 2);
            const auto got = this->run({{0, {first}}, {30, {next}}});
            ASSERT_EQ(got.at(2).cached_prompt_tokens, 192);
            this->expectCold(got, {first, next});
            this->expectCacheOff(got, {first, next});
        }
    };
    using PooledCPUBatchingHybridWideFP32 = PooledHybridServerGeometry<false>;
    using PooledCPUBatchingHybridWideQ16 = PooledHybridServerGeometry<true>;

    /** @test Wide prefill steps and a restored boundary give the bytes of one cold prompt. */
    TEST_F(PooledCPUBatchingHybridWideFP32, RestoredBoundariesMatchColdRequests) { runWideChunkContract(); }
    TEST_F(PooledCPUBatchingHybridWideQ16, RestoredBoundariesMatchColdRequests) { runWideChunkContract(); }

    using PooledCPUBatchingHybridPrefixFP32 = PooledPrefix<PooledCPUBatchingHybrid, false, false>;
    using PooledCPUBatchingHybridPrefixQ16 = PooledPrefix<PooledCPUBatchingHybrid, true, false>;
    using PooledCPUBatchingHybridDiskFP32 = PooledPrefix<PooledCPUBatchingHybrid, false, true>;
    using PooledCPUBatchingHybridDiskQ16 = PooledPrefix<PooledCPUBatchingHybrid, true, true>;
    using PooledCPUBatchingMoEPrefixFP32 = PooledPrefix<PooledCPUBatchingMoE, false, false>;
    using PooledCPUBatchingMoEPrefixQ16 = PooledPrefix<PooledCPUBatchingMoE, true, false>;
    using PooledCPUBatchingMoEDiskQ16 = PooledPrefix<PooledCPUBatchingMoE, true, true>;

    /** @test Shared, extended, changed and repeated prompts reuse saved boundaries and keep cold bytes. */
    TEST_F(PooledCPUBatchingHybridPrefixFP32, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingHybridPrefixQ16, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingMoEPrefixFP32, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingMoEPrefixQ16, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    /** @test Image pressure moves a whole hybrid prefix to disk and back. */
    TEST_F(PooledCPUBatchingHybridDiskFP32, DemotedPrefixReturnsWithItsRecurrentState) { runDiskContract(); }
    TEST_F(PooledCPUBatchingHybridDiskQ16, DemotedPrefixReturnsWithItsRecurrentState) { runDiskContract(); }
    TEST_F(PooledCPUBatchingMoEDiskQ16, DemotedPrefixReturnsWithItsRecurrentState) { runDiskContract(); }

    /** @brief A file with a tiny random model; it exists as long as the process. */
    class TinyModelFile
    {
    public:
        explicit TinyModelFile(void (*write)(const std::string &))
        {
            const int file = ::mkstemps(path_.data(), 5);
            if (file < 0) throw std::runtime_error("cannot create a model file");
            ::close(file);
            write(path_);
        }
        ~TinyModelFile() { ::unlink(path_.c_str()); }
        const std::string &path() const { return path_; }

    private:
        std::string path_ = "/tmp/llaminar-cb-model-XXXXXX.gguf";
    };

    /** @brief Pages: K, V and indexer keys of its sparse attention. Seats: the history of its gated delta products. */
    struct NemoChonkModel
    {
        static constexpr const char *kName = "NemoChonk";
        static constexpr void (*write)(const std::string &) = writeTinyNemoChonk;
        static constexpr int kPage = 16;
        static constexpr std::size_t kSmallPoolMB = 5;
        static constexpr std::size_t kTightPoolBytes = 5ull << 19;
        static constexpr int kTightPrompt = 230, kTightOutput = 14;
    };
    /** @brief Pages: compressed kv and indexer keys. Seats: the raw window and the rows its compressors carry. */
    struct DeepSeekV4Model
    {
        static constexpr const char *kName = "DeepSeekV4";
        static constexpr void (*write)(const std::string &) = writeTinyDeepSeekV4;
        static constexpr int kPage = 128; ///< One row of its coarsest compressor.
        static constexpr std::size_t kSmallPoolMB = 10;
        static constexpr std::size_t kTightPoolBytes = 256ull << 10;
        static constexpr int kTightPrompt = 250, kTightOutput = 140; ///< Two pages each at first, four at the end.
    };
#ifdef LLAMINAR_TEST_QWEN4EXP_LAYERS
    /** @brief Pages: K, V and index keys. Seats: GDN state, the raw rows of the index and n-gram histories. */
    struct Qwen4ExpModel
    {
        static constexpr const char *kName = "Qwen4Exp";
        static constexpr void (*write)(const std::string &) = writeReducedQwen4ExpMain;
        static constexpr int kPage = 16;
        static constexpr std::size_t kSmallPoolMB = 160;
        static constexpr std::size_t kTightPoolBytes = 3ull << 20;
        static constexpr int kTightPrompt = 230, kTightOutput = 14;
    };
    using OwnStateModels = ::testing::Types<Qwen4ExpModel>;
#else
    using OwnStateModels = ::testing::Types<NemoChonkModel, DeepSeekV4Model>;
#endif
    struct OwnStateModelNames
    {
        template <class Model>
        static std::string GetName(int) { return Model::kName; }
    };

    /** @brief A model that fixes the form of its attention state itself. No KV codec applies. */
    template <class Model>
    class PooledCPUBatchingOwnState : public PooledCPUBatchingHybrid
    {
    protected:
        const char *codec() const override { return "auto"; }
        std::string defaultModel() const override
        {
            static const TinyModelFile file(Model::write);
            return file.path();
        }
        const char *modelOverrideVariable() const override { return ""; } // The pool sizes fit this file only.
        void adjust(OrchestrationConfig &config) const override
        {
            PooledCPUBatchingHybrid::adjust(config);
            config.prefill_max_bucket_size = std::max(64, Model::kPage);
        }
    };
    template <class Model, bool kDisk>
    class PooledOwnStatePrefix : public PooledPrefix<PooledCPUBatchingOwnState<Model>, false, kDisk>
    {
    protected:
        const char *codec() const override { return "auto"; }
        int pageEnd() const override { return 150 / Model::kPage * Model::kPage; }
        std::size_t smallPoolMB() const override { return Model::kSmallPoolMB; }
    };
    template <class Model>
    class PooledCPUBatchingOwnStatePrefix : public PooledOwnStatePrefix<Model, false> {};
    template <class Model>
    class PooledCPUBatchingOwnStateDisk : public PooledOwnStatePrefix<Model, true> {};
    template <class Model>
    class PooledCPUBatchingOwnStateTightPool : public PooledCPUBatchingOwnState<Model>
    {
    protected:
        bool prefixCache() const override { return true; }
        void adjust(OrchestrationConfig &config) const override
        {
            PooledCPUBatchingOwnState<Model>::adjust(config);
            config.max_seq_len = 512;
            config.prefix_cache.ram_budget_bytes = Model::kTightPoolBytes;
            config.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::Off;
            config.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
            config.prefix_cache.disk_budget_bytes = 1ull << 30;
        }
    };
    TYPED_TEST_SUITE(PooledCPUBatchingOwnState, OwnStateModels, OwnStateModelNames);
    TYPED_TEST_SUITE(PooledCPUBatchingOwnStatePrefix, OwnStateModels, OwnStateModelNames);
    TYPED_TEST_SUITE(PooledCPUBatchingOwnStateDisk, OwnStateModels, OwnStateModelNames);
    TYPED_TEST_SUITE(PooledCPUBatchingOwnStateTightPool, OwnStateModels, OwnStateModelNames);

    /** @test Grouped requests and a reused seat give every request the bytes of its run alone and of the
     * scalar path, which keeps the state in banks of its own. */
    TYPED_TEST(PooledCPUBatchingOwnState, StateInPagesAndSeatsMatchesSoloAndScalar) { this->runHybridPoolContract(); }
    /** @brief The same runner without a page pool: requests wait for each other. */
    class SingleRequestServing : public PooledCPUBatchingOwnState<NemoChonkModel>
    {
    protected:
        void adjust(OrchestrationConfig &config) const override
        {
            PooledCPUBatchingOwnState::adjust(config);
            config.serve_mode = false; // Only HTTP serving takes the pool.
            config.batch_size = 1;
        }
        int capacity() const override { return 1; }
    };
    /** @test Requests at the same time get the output of their run alone, and a session ends and opens again. */
    TEST_F(SingleRequestServing, RunsRequestsInTurnAndEndsItsSession)
    {
        ASSERT_FALSE(runner_->servingBatchUnsupportedReason().empty());
        ASSERT_EQ(runner_->servingBatchCapacity(), 1);
        const std::vector<ServingBatchRequest> all{makeRequest(1, 9, 6, 0.0f, 1), makeRequest(2, 80, 4, 0.8f, 5),
            makeRequest(3, 21, 5, 0.0f, 1)};
        std::map<std::uint64_t, Outcome> alone;
        for (const auto &request : all) alone[request.id] = run({{0, {request}}}, {}, 1).at(request.id);
        const auto together = run({{0, all}}, {}, 1);
        for (const auto &request : all)
        {
            EXPECT_EQ(together.at(request.id).finish, ServingFinishReason::Length);
            EXPECT_EQ(together.at(request.id).tokens, alone.at(request.id).tokens) << request.id;
        }
    }

    /** @brief The scalar path of a model whose output stage can find a greedy token alone. */
    class PooledCPUBatchingOwnStateScalarPath : public PooledCPUBatchingOwnState<DeepSeekV4Model>
    {
    protected:
        void adjust(OrchestrationConfig &config) const override
        {
            PooledCPUBatchingOwnState::adjust(config);
            config.serve_mode = false;
            config.batch_size = 1;
        }
        int capacity() const override { return 1; }
        /** @brief Tokens and logit digests of four steps after a prompt; digest zero where the runner gives no logits. */
        std::pair<std::vector<std::int32_t>, std::vector<std::uint64_t>> steps(const std::vector<std::int32_t> &forced)
        {
            const auto request = makeRequest(1, 9, 4, 0.0f, 1);
            runner_->setSamplingParams(request.sampling);
            EXPECT_TRUE(runner_->prefill(request.prompt)) << runner_->lastError();
            std::pair<std::vector<std::int32_t>, std::vector<std::uint64_t>> result;
            for (std::size_t i = 0; i < 4; ++i)
            {
                const auto step = forced.empty() ? runner_->decodeStep() : runner_->forceDecodeToken(forced[i]);
                EXPECT_EQ(step.tokens.size(), 1u) << step.error;
                if (step.tokens.size() != 1u) break;
                const float *logits = runner_->lastLogits();
                result.first.push_back(step.tokens.front());
                result.second.push_back(logits ? decisionDigest(logits) : 0u);
            }
            runner_->clearCache();
            return result;
        }
    };
    /** @test A greedy step that found its token alone gives no logits, and never those of an older step. Who asks gets them all. */
    TEST_F(PooledCPUBatchingOwnStateScalarPath, GreedyStepsGiveTheirOwnLogitsOrNone)
    {
        const auto fast = steps({});
        ASSERT_EQ(fast.second.size(), 4u);
        EXPECT_NE(fast.second[0], 0u) << "the first token comes from the logits of the prompt";
        for (std::size_t i = 1; i < 4; ++i) EXPECT_EQ(fast.second[i], 0u) << "step " << i;

        runner_->setSkipLogitsGatherDecode(false);
        const auto complete = steps({}), forced = steps(fast.first);
        EXPECT_EQ(complete.first, fast.first);
        EXPECT_EQ(complete.second, forced.second);
        EXPECT_EQ(std::set<std::uint64_t>(complete.second.begin(), complete.second.end()).size(), 4u);

        runner_->setSkipLogitsGatherDecode(true);
        EXPECT_EQ(steps({}), fast);
    }

    /** @brief What the benchmark command makes of a configuration. */
    template <class Base>
    class BenchmarkOf : public Base
    {
    protected:
        bool prefixCache() const override { return true; } // The runner turns it off.
        void adjust(OrchestrationConfig &config) const override
        {
            Base::adjust(config);
            config.serve_mode = false;
            config.benchmark_mode = config.local_requests = true;
        }
        /** @brief Time a group as BenchmarkRunner does. @return The tokens of every request. */
        std::vector<std::vector<std::int32_t>> measure(const std::vector<std::vector<int>> &prompts, int count)
        {
            InferenceRunnerAdapter adapter(this->runner_.get());
            SamplingParams greedy;
            greedy.temperature = 0.0f;
            adapter.setDecodeSamplingParams(greedy);
            EXPECT_TRUE(adapter.configureMTPRequestStopTokens({}));
            std::vector<std::vector<std::int32_t>> tokens(prompts.size());
            for (int repeat = 0; repeat < 2; ++repeat) // The second one must compute its prompt again.
            {
                adapter.clear_cache();
                EXPECT_TRUE(adapter.purgePrefixCache());
                EXPECT_TRUE(prompts.size() == 1 ? adapter.forward(prompts[0].data(), static_cast<int>(prompts[0].size()))
                                                : adapter.prefillBatchForBenchmark(prompts));
                for (auto &own : tokens) own.clear();
                while (static_cast<int>(tokens[0].size()) < count)
                {
                    const int left = count - static_cast<int>(tokens[0].size());
                    adapter.setDecodeStepTokenBudget(left);
                    const auto step = adapter.decodeBatchStepForBenchmark(static_cast<int>(prompts.size()));
                    EXPECT_TRUE(step.error.empty()) << step.error;
                    if (!step.error.empty() || step.tokens_by_request.size() != prompts.size()) return tokens;
                    for (std::size_t i = 0; i < tokens.size(); ++i)
                    {
                        const auto &own = step.tokens_by_request[i];
                        EXPECT_LE(own.size(), static_cast<std::size_t>(left)) << "beyond the budget";
                        EXPECT_FALSE(own.empty());
                        if (own.empty()) return tokens;
                        tokens[i].insert(tokens[i].end(), own.begin(), own.end());
                    }
                }
            }
            rounds_ = adapter.prefixStateProbe().mtp_verifier_runs;
            return tokens;
        }
        std::uint64_t rounds_ = 0; ///< MTP verifiers of the last measure().
    };
    using BenchmarkOnPool = BenchmarkOf<PooledCPUBatchingOwnState<NemoChonkModel>>;

    /** @test The benchmark measures the serving session: its tokens are those that the session serves. */
    TEST_F(BenchmarkOnPool, MeasuresTheServingSession)
    {
        ASSERT_TRUE(runner_->servingBatchUnsupportedReason().empty());
        const auto a = makeRequest(1, 80, 12, 0.0f, 1), b = makeRequest(2, 80, 12, 0.0f, 1);
        const auto want = run({{0, {a}}}).at(1).tokens, other = run({{0, {b}}}).at(2).tokens;
        const std::vector<int> prompt(a.prompt.begin(), a.prompt.end()), second(b.prompt.begin(), b.prompt.end());
        EXPECT_EQ(measure({prompt}, 12), (std::vector<std::vector<std::int32_t>>{want}));
        EXPECT_EQ(measure({prompt, second, prompt}, 12), (std::vector<std::vector<std::int32_t>>{want, other, want}));
        auto again = a;
        again.id = 3;
        EXPECT_EQ(run({{0, {a}}, {40, {again}}}).at(3).cached_prompt_tokens, 0) << "a benchmark reuses nothing";
    }

    /** @test A runner ends an open session before its device retires, also when the owner of the session lives longer. */
    TEST_F(BenchmarkOnPool, ShutdownEndsTheOpenSession)
    {
        const auto a = makeRequest(1, 80, 12, 0.0f, 1);
        const std::vector<int> prompt(a.prompt.begin(), a.prompt.end());
        InferenceRunnerAdapter adapter(runner_.get());
        ASSERT_TRUE(adapter.forward(prompt.data(), static_cast<int>(prompt.size())));
        ASSERT_FALSE(runner_->servingBatchIdle());
        runner_->shutdown();
        EXPECT_TRUE(runner_->servingBatchIdle());
        EXPECT_FALSE(runner_->submitServingRequest(a));
    }

    /** @test Restored prefixes bring pages and fixed-size state back together. */
    TYPED_TEST(PooledCPUBatchingOwnStatePrefix, RestoredBoundariesMatchColdRequests) { this->runRamContract(); }
    TYPED_TEST(PooledCPUBatchingOwnStateDisk, DemotedPrefixReturnsWithItsFixedState) { this->runDiskContract(); }
    /** @test The pages of the youngest request move out and come back; its seat keeps the rest. */
    TYPED_TEST(PooledCPUBatchingOwnStateTightPool, YoungestRequestsMoveOutAndFinishExactly)
    {
        constexpr int kPrompt = TypeParam::kTightPrompt, kOutput = TypeParam::kTightOutput;
        this->checkOvercommittedPeaks({makeRequest(1, kPrompt, kOutput, 0.0f, 1), makeRequest(2, kPrompt, kOutput, 0.0f, 2),
                                          makeRequest(3, kPrompt - 30, kOutput, 0.8f, 3)}, Yields::MovesOut);
    }

    struct DeepSeekV4VisionModel : DeepSeekV4Model
    {
        static constexpr void (*write)(const std::string &) = writeTinyDeepSeekV4Vision;
    };
    class PooledCPUBatchingImages : public PooledCPUBatchingOwnState<DeepSeekV4VisionModel>
    {
    protected:
        bool prefixCache() const override { return true; }

        /** @brief Text, a picture of 60 slots between its start and end marks from token @p at on, and text. */
        static ServingBatchRequest illustrated(std::uint64_t id, int at, int length, int salt, unsigned picture)
        {
            using deepseek4::ImageSentinel;
            constexpr int kWidth = 256, kSlots = 60;
            auto request = makeRequest(id, length, 6, 0.0f, 1, salt);
            request.record_logit_digests = true;
            auto rows = std::make_shared<PromptEmbeddingRows>();
            rows->width = kWidth;
            rows->position_rows.assign(request.prompt.size(), 0);
            std::mt19937 random(picture);
            std::normal_distribution<float> value;
            for (int slot = 0; slot < kSlots + 2; ++slot)
            {
                const auto mark = slot == 0 ? ImageSentinel::Start : slot > kSlots ? ImageSentinel::End : ImageSentinel::Image;
                request.prompt[at + slot] = deepseek4::kImageSentinelBase + static_cast<std::int32_t>(mark);
                rows->position_rows[at + slot] = slot + 1;
                for (int i = 0; i < kWidth; ++i) rows->rows.push_back(value(random));
            }
            rows->atomic_spans = {{at, at + kSlots + 2}};
            request.prompt_rows = std::move(rows);
            return request;
        }
    };

    /** @test Requests with pictures run beside others with the bytes of their run alone and of the
     * scalar path; a prefix with a picture is reused for the same picture only. */
    TEST_F(PooledCPUBatchingImages, PicturesMatchSoloAndScalarAndShareTheirPrefix)
    {
        const auto a = illustrated(1, 100, 202, 1, 7), b = illustrated(2, 100, 202, 1, 8);
        const auto c = illustrated(3, 20, 202, 1, 7);
        auto d = illustrated(4, 20, 230, 1, 7), e = illustrated(5, 20, 230, 1, 8);
        for (auto *request : {&d, &e}) // The same first page as c, then other text.
            std::copy_n(makeRequest(9, 90, 1, 0.0f, 1, 6).prompt.begin(), 90, request->prompt.begin() + 140);
        auto text = c; // The same tokens without a picture, in one chunk on every path.
        text.id = 6;
        text.prompt_rows.reset();
        const std::vector<ServingBatchRequest> all{a, b, c, d, e, text};
        std::map<std::uint64_t, Outcome> alone;
        for (const auto &request : all) alone[request.id] = solo(request);
        std::set<std::vector<std::uint64_t>> different;
        for (const auto &[id, outcome] : alone)
        {
            ASSERT_EQ(outcome.finish, ServingFinishReason::Length) << id;
            ASSERT_EQ(outcome.cached_prompt_tokens, 0) << id;
            different.insert(outcome.logit_digests);
        }
        EXPECT_EQ(different.size(), all.size()) << "every picture changes the output";

        expectSameAs(run({{0, {a, b}}, {1, {text, c}}, {2, {d, e}}}), alone, "together");

        auto again = a;
        again.id = 7;
        auto want = alone;
        want[7] = alone.at(1);
        const auto reused = run({{0, {a, c}}, {40, {b, d}}, {80, {e, text, again}}}, {}, 2);
        expectSameAs(reused, want, "after others");
        EXPECT_EQ(reused.at(4).cached_prompt_tokens, 128) << "the page after the same picture";
        EXPECT_EQ(reused.at(7).cached_prompt_tokens, 202);
        for (const auto id : {2, 5, 6}) EXPECT_EQ(reused.at(id).cached_prompt_tokens, 0) << id;

        expectSameAs(scalarReference(all), alone, "scalar path");
    }

    /** @test MoE fp32 on the pool: grouped, seat-reuse and maintained rows equal solo and the scalar path. */
    TEST_F(PooledCPUBatchingMoEFP32, RoutedExpertRowsMatchSoloAndScalar)
    {
        runMoEPoolContract();
    }

    /** @test MoE q16_1 (the CPU default codec) on the pool, same contract. */
    TEST_F(PooledCPUBatchingMoEQ16, RoutedExpertRowsMatchSoloAndScalar)
    {
        runMoEPoolContract();
    }
} // namespace llaminar2::test

namespace llaminar2::test
{
    namespace
    {
        /**
         * @brief MTP rounds on the paged KV pool.
         *
         * The model is Qwen3.5-0.8B as ggml-org publishes it, with its trained
         * predictor. It has attention and recurrent layers, so a rejected draft
         * must leave neither pages nor recurrent state behind. The main and the
         * MTP-shifted histories are two page classes of the pool, and every
         * request decodes in speculative rounds.
         *
         * Oracle: the same model and codec served on the pool with MTP off. For
         * greedy and authored-seed requests MTP commits exactly the serial
         * decoder's tokens, so tokens AND decision-logit digests must be equal,
         * alone, grouped and in a reused seat.
         */
        class PooledCPUBatchingMTP : public ContinuousBatchingCPU
        {
        protected:
            virtual const char *codec() const = 0;
            /** @brief Pin a fixed draft depth (positive), or keep the default dynamic learner (zero). */
            virtual int fixedDepth() const = 0;
            std::string defaultModel() const override { return "models/Qwen3.5-0.8B-Q8_0.gguf"; }
            const char *modelOverrideVariable() const override { return "LLAMINAR_CB_MTP_TEST_MODEL"; }
            void adjust(OrchestrationConfig &config) const override
            {
                config.mtp.enabled = true;
                config.mtp_activation_policy = MTPActivationPolicy::Enabled;
                if (fixedDepth() > 0)
                {
                    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
                    config.mtp.draft_tokens = fixedDepth();
                }
                config.kv_cache_precision = codec();
                config.prefix_cache.block_size = 16;
                config.prefill_max_bucket_size = 64;
                config.prefix_cache.ram_budget_bytes = 1024ull * 1024ull * 1024ull;
                config.prefix_cache.ram_budget_authored = true;
                config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
            }

            /** @brief Outcomes of the same requests on the pool with MTP off (oracle). */
            std::map<std::uint64_t, Outcome> mtpOffReference(
                const std::map<int, std::vector<ServingBatchRequest>> &entries, int capacity)
            {
                auto speculative = std::move(runner_);
                OrchestrationConfig config = speculative->config();
                config.mtp.enabled = false;
                config.mtp_activation_policy = MTPActivationPolicy::Disabled;
                runner_ = TestOrchestrationHelper::create(config);
                EXPECT_NE(runner_, nullptr);
                std::map<std::uint64_t, Outcome> outcomes;
                if (runner_ && runner_->initialize())
                    outcomes = run(entries, {}, capacity);
                else
                    ADD_FAILURE() << "MTP-off reference runner failed: " << (runner_ ? runner_->lastError() : "");
                runner_ = std::move(speculative);
                return outcomes;
            }

            /** @brief Alone, grouped with seat reuse, and against MTP off: equal bytes; MTP rounds ran. */
            void runMTPPoolContract()
            {
                auto a = makeRequest(1, 9, 24, 0.0f, 1);
                auto b = makeRequest(2, 21, 6, 0.0f, 1);
                auto c = makeRequest(3, 150, 12, 0.8f, 5); // three prompt chunks, stochastic, authored seed
                for (auto *r : {&a, &b, &c})
                    r->record_logit_digests = true;
                PerfStatsCollector::reset();
                std::map<std::uint64_t, Outcome> solo_pool;
                for (const auto &request : {a, b, c})
                    solo_pool[request.id] = solo(request);
                for (const auto &[id, outcome] : solo_pool)
                {
                    ASSERT_EQ(outcome.logit_digests.size(), outcome.tokens.size()) << "request " << id;
                    ASSERT_FALSE(outcome.tokens.empty()) << "request " << id;
                    EXPECT_EQ(outcome.pooled_source_tier, "-") << "request " << id << " did not run on the pool";
                }
                // MTP proof: rounds ran, drafts were proposed and accepted.
                EXPECT_GT(perfCounter("mtp", "verifier_runs"), 0.0);
                EXPECT_GT(perfCounter("mtp", "draft_steps"), 0.0);
                EXPECT_GT(perfCounter("mtp", "accepted_tokens"), 0.0);

                // Two seats: A and B fill them, C waits and takes B's retired
                // seat while A is still decoding.
                const std::map<int, std::vector<ServingBatchRequest>> together{{0, {a, b}}, {3, {c}}};
                const auto composed = run(together, {}, 2);
                expectSameAs(composed, solo_pool, "MTP pool, composed");

                // The serial decoder's bytes: the same requests with MTP off.
                const auto serial = mtpOffReference(together, 2);
                expectSameAs(serial, solo_pool, "MTP off oracle");

                // All seats, and requests that end one after the other: verifiers of
                // four, three and two requests. Each still gets its own bytes.
                std::vector<ServingBatchRequest> four;
                for (int i = 0; i < kCapacity; ++i)
                    four.push_back(makeRequest(10 + i, 12 + 7 * i, 10 + 8 * i, i % 2 ? 0.8f : 0.0f, 3 + i));
                std::map<std::uint64_t, Outcome> alone;
                for (auto &request : four)
                {
                    request.record_logit_digests = true;
                    alone[request.id] = solo(request);
                }
                PerfStatsCollector::reset();
                expectSameAs(run({{0, four}}), alone, "MTP, all seats");
                EXPECT_LT(perfCounter("mtp", "verifier_forwards") * 3, perfCounter("mtp", "verifier_runs") * 2)
                    << "requests share verifiers";
            }
        };

        /** fp32 with a pinned depth of three drafts per round. */
        class PooledCPUBatchingMTPFP32 : public PooledCPUBatchingMTP
        {
        protected:
            const char *codec() const override { return "fp32"; }
            int fixedDepth() const override { return 3; }
        };

        /** q16_1 (the CPU default codec) with the default dynamic depth learner. */
        class PooledCPUBatchingMTPQ16 : public PooledCPUBatchingMTP
        {
        protected:
            const char *codec() const override { return "q16_1"; }
            int fixedDepth() const override { return 0; }
        };

        /** @brief A codec whose pages start with a key basis, in both page classes. */
        class PooledCPUBatchingMTPQ8 : public PooledCPUBatchingMTP
        {
        protected:
            const char *codec() const override { return "q8_1"; }
            int fixedDepth() const override { return 0; }
        };

        /** @brief Prefix reuse with MTP: shifted pages and the waiting hidden state come back too. */
        template <class Base, bool kQ16, bool kDisk>
        class PooledMTPPrefix : public PooledPrefix<Base, kQ16, kDisk>
        {
        protected:
            int pageEnd() const override { return 143; } // One token earlier: the last pair contains the next token.
            std::size_t smallPoolMB() const override { return 160; }
            void afterRamContract(const std::map<std::uint64_t, Outcome> &got,
                                  const std::vector<ServingBatchRequest> &requests) override
            {
                std::map<int, std::vector<ServingBatchRequest>> each;
                for (const auto &request : requests) each[static_cast<int>(each.size()) * 60].push_back(request);
                this->expectSameAs(this->mtpOffReference(each, 1), got, "MTP off oracle");
            }
        };
        using PooledCPUBatchingMTPPrefixFP32 = PooledMTPPrefix<PooledCPUBatchingMTPFP32, false, false>;
        using PooledCPUBatchingMTPPrefixQ16 = PooledMTPPrefix<PooledCPUBatchingMTPQ16, true, false>;
        using PooledCPUBatchingMTPDiskQ16 = PooledMTPPrefix<PooledCPUBatchingMTPQ16, true, true>;

        /** @brief Room for one full context of 256 tokens and little more. */
        class PooledCPUBatchingMTPTightPool : public PooledCPUBatchingMTPQ16
        {
        protected:
            virtual std::size_t poolMB() const { return 6; }
            bool prefixCache() const override { return true; }
            void adjust(OrchestrationConfig &config) const override
            {
                PooledCPUBatchingMTPQ16::adjust(config);
                config.max_seq_len = 256;
                config.prefix_cache.ram_budget_bytes = poolMB() << 20;
                config.prefix_cache.terminal_state = PrefixCacheTerminalStateMode::Off;
                config.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
                config.prefix_cache.disk_budget_bytes = 2ull << 30;
            }
        };

        /** @brief The same with routed experts, whose placement no seat carries. Pages and recurrent state are larger. */
        template <class Base>
        class WithRoutedExperts : public Base
        {
        protected:
            std::string defaultModel() const override { return "models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"; }
            const char *modelOverrideVariable() const override { return "LLAMINAR_CB_MOE_MTP_TEST_MODEL"; }
        };
        using PooledCPUBatchingMTPMoE = WithRoutedExperts<PooledCPUBatchingMTPPrefixQ16>;
        class PooledCPUBatchingMTPMoEDisk : public WithRoutedExperts<PooledCPUBatchingMTPDiskQ16>
        {
            std::size_t smallPoolMB() const override { return 320; }
        };
        class PooledCPUBatchingMTPMoETightPool : public WithRoutedExperts<PooledCPUBatchingMTPTightPool>
        {
            std::size_t poolMB() const override { return 9; }
        };
    } // namespace

    /** @brief NemoChonk with a predictor: its own page class holds K, V and index keys. */
    class PooledCPUBatchingMTPNemoChonk : public PooledCPUBatchingMTP
    {
    protected:
        const char *codec() const override { return "auto"; }
        int fixedDepth() const override { return 3; }
        std::string defaultModel() const override
        {
            static const TinyModelFile file(writeTinyNemoChonkWithPredictor);
            return file.path();
        }
        const char *modelOverrideVariable() const override { return ""; }
    };
    TEST_F(PooledCPUBatchingMTPNemoChonk, RoundsMatchSoloGroupedAndMTPOff) { runMTPPoolContract(); }
    template <bool kDisk>
    class PooledCPUBatchingMTPNemoChonkPrefix : public PooledMTPPrefix<PooledCPUBatchingMTPNemoChonk, false, kDisk>
    {
    protected:
        const char *codec() const override { return "auto"; }
        std::size_t smallPoolMB() const override { return NemoChonkModel::kSmallPoolMB + 3; } // Pages of both histories.
    };
    using PooledCPUBatchingMTPNemoChonkRam = PooledCPUBatchingMTPNemoChonkPrefix<false>;
    using PooledCPUBatchingMTPNemoChonkDisk = PooledCPUBatchingMTPNemoChonkPrefix<true>;
    /** @test Both histories, the seat state and the waiting hidden row come back from one saved boundary. */
    TEST_F(PooledCPUBatchingMTPNemoChonkRam, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingMTPNemoChonkDisk, DemotedPrefixReturnsWithBothHistories) { runDiskContract(); }
#ifdef LLAMINAR_TEST_QWEN4EXP_LAYERS
    /** @brief Qwen4exp with its separate predictor file. */
    class PooledCPUBatchingMTPQwen4Exp : public PooledCPUBatchingMTPNemoChonk
    {
    protected:
        std::string defaultModel() const override
        {
            static const TinyModelFile file(writeQuietQwen4Exp);
            return file.path();
        }
        void adjust(OrchestrationConfig &config) const override
        {
            static const TinyModelFile predictor(writeQuietQwen4ExpPredictor);
            PooledCPUBatchingMTPNemoChonk::adjust(config);
            config.shared_predictor.emplace(predictor.path());
        }
    };
    template <bool kDisk>
    class PooledCPUBatchingMTPQwen4ExpPrefix : public PooledMTPPrefix<PooledCPUBatchingMTPQwen4Exp, false, kDisk>
    {
    protected:
        const char *codec() const override { return "auto"; }
        int pageEnd() const override { return 144; } // The waiting hidden row is part of the saved state.
        std::size_t smallPoolMB() const override { return Qwen4ExpModel::kSmallPoolMB; }
    };
    using PooledCPUBatchingMTPQwen4ExpRam = PooledCPUBatchingMTPQwen4ExpPrefix<false>;
    using PooledCPUBatchingMTPQwen4ExpDisk = PooledCPUBatchingMTPQwen4ExpPrefix<true>;
    /** @test The predictor drafts from pages of its own, and accepted and rejected rows leave the same state. */
    TEST_F(PooledCPUBatchingMTPQwen4Exp, RoundsMatchSoloGroupedAndMTPOff) { runMTPPoolContract(); }
    TEST_F(PooledCPUBatchingMTPQwen4ExpRam, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingMTPQwen4ExpDisk, DemotedPrefixReturnsWithBothHistories) { runDiskContract(); }
#endif
    using BenchmarkOnPoolMTP = BenchmarkOf<PooledCPUBatchingMTPNemoChonk>;
    /** @test Its MTP rounds are reported and change no token. */
    TEST_F(BenchmarkOnPoolMTP, ReportsTheRoundsOfTheSession)
    {
        const auto a = makeRequest(1, 40, 24, 0.0f, 1);
        const auto want = run({{0, {a}}}).at(1).tokens;
        EXPECT_EQ(measure({{a.prompt.begin(), a.prompt.end()}}, 24), (std::vector<std::vector<std::int32_t>>{want}));
        EXPECT_GT(rounds_, 0u);
    }

    /** @test fp32: MTP rounds on the pool commit the serial decoder's bytes alone, grouped and in a reused seat. */
    TEST_F(PooledCPUBatchingMTPFP32, RoundsMatchSoloGroupedAndMTPOff)
    {
        runMTPPoolContract();
    }

    /** @test q16_1: same contract on the CPU default codec. */
    TEST_F(PooledCPUBatchingMTPQ16, RoundsMatchSoloGroupedAndMTPOff)
    {
        runMTPPoolContract();
    }

    TEST_F(PooledCPUBatchingMTPQ8, RoundsMatchSoloGroupedAndMTPOff) { runMTPPoolContract(); }

    /** @test Shared, extended, changed and repeated prompts reuse saved boundaries and keep cold bytes. */
    TEST_F(PooledCPUBatchingMTPPrefixFP32, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingMTPPrefixQ16, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    TEST_F(PooledCPUBatchingMTPMoE, RoundsMatchSoloGroupedAndMTPOff) { runMTPPoolContract(); }
    TEST_F(PooledCPUBatchingMTPMoE, RestoredBoundariesMatchColdRequests) { runRamContract(); }
    /** @test A prefix with both histories moves to disk and back. */
    TEST_F(PooledCPUBatchingMTPDiskQ16, DemotedPrefixReturnsWithItsRecurrentState) { runDiskContract(); }
    TEST_F(PooledCPUBatchingMTPMoEDisk, DemotedPrefixReturnsWithItsRecurrentState) { runDiskContract(); }

    /** @test Both histories of the youngest request move out and come back. Its recurrent
     * state and the hidden state that waits for the next token stay in its seat. All
     * prompts fit, but not all of what the four requests produce. */
    TEST_F(PooledCPUBatchingMTPTightPool, YoungestRequestsMoveOutAndFinishExactly)
    {
        checkOvercommittedPeaks({makeRequest(1, 60, 60, 0.0f, 1), makeRequest(2, 60, 60, 0.0f, 2),
                                    makeRequest(3, 60, 60, 0.0f, 3), makeRequest(4, 60, 60, 0.8f, 4)}, Yields::MovesOut);
    }
    TEST_F(PooledCPUBatchingMTPMoETightPool, YoungestRequestsMoveOutAndFinishExactly)
    {
        checkOvercommittedPeaks({makeRequest(1, 60, 60, 0.0f, 1), makeRequest(2, 60, 60, 0.0f, 2),
                                    makeRequest(3, 60, 60, 0.0f, 3), makeRequest(4, 60, 60, 0.8f, 4)}, Yields::MovesOut);
    }
} // namespace llaminar2::test
