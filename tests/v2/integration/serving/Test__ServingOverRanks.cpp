/**
 * @file Test__ServingOverRanks.cpp
 * @brief Continuous batching of a model that tensor parallelism splits among MPI ranks.
 *
 * Runs with any number of CPU ranks that divides the heads of the model. The
 * first rank owns the session, and the others follow its commands as they do
 * in a server. Every answer must equal the one that the same ranks give over a
 * ring cache with one request at a time.
 */
#include <gtest/gtest.h>

#include "backends/BackendManager.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "utils/NUMATopology.h"
#include "utils/PerfStatsCollector.h"
#include "utils/TestOrchestrationHelper.h"
#include "utils/TinyModelGGUF.h"

#include <mpi.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        constexpr int kSeats = 4;

        int worldRank()
        {
            int rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            return rank;
        }
        int worldSize()
        {
            int size = 1;
            MPI_Comm_size(MPI_COMM_WORLD, &size);
            return size;
        }
        /** @return The NUMA node of every rank, or -1 where it is unknown. On a host with several sockets the ranks are on different ones. */
        const std::vector<int> &rankNodes()
        {
            static const std::vector<int> nodes = [] {
                const auto numa = NUMATopology::detectLocalNUMANode();
                const int own = numa.detection_succeeded ? numa.local_numa_node : -1;
                std::vector<int> all(static_cast<std::size_t>(worldSize()), -1);
                MPI_Allgather(&own, 1, MPI_INT, all.data(), 1, MPI_INT, MPI_COMM_WORLD);
                return all;
            }();
            return nodes;
        }

        /** @brief A tiny model that the first rank writes for all of them. */
        struct TinyModel
        {
            const char *name;
            void (*write)(const std::string &path);
            int layers;
            bool predictor; ///< It has MTP and recurrent state.
        };
        std::ostream &operator<<(std::ostream &out, const TinyModel &model) { return out << model.name; }

        class ServingOverRanks : public ::testing::TestWithParam<TinyModel>
        {
        protected:
            void SetUp() override
            {
                ASSERT_GT(worldSize(), 1) << "run this with several ranks";
                for (const int node : rankNodes()) ASSERT_GE(node, 0) << "a rank is not bound to one NUMA node";
                char pattern[] = "/tmp/llaminar-ranks-XXXXXX";
                if (worldRank() == 0)
                {
                    ASSERT_NE(::mkdtemp(pattern), nullptr);
                    GetParam().write(std::string(pattern) + "/model.gguf");
                }
                MPI_Bcast(pattern, sizeof(pattern), MPI_CHAR, 0, MPI_COMM_WORLD);
                directory_ = pattern;
                if (!hasCPUBackend()) initCPUBackend(rankNodes().at(static_cast<std::size_t>(worldRank())));
            }
            void TearDown() override
            {
                MPI_Barrier(MPI_COMM_WORLD);
                if (worldRank() == 0) std::filesystem::remove_all(directory_);
            }

            /** @param stages Pipeline stages, each on one rank; one makes all ranks share every layer. */
            OrchestrationConfig config(int stages = 1) const
            {
                OrchestrationConfig config;
                config.model_path = directory_ + "/model.gguf";
                config.max_seq_len = 512;
                for (int stage = 0, first = 0; stage < stages; ++stage)
                {
                    const auto name = std::to_string(stage);
                    const int next = GetParam().layers * (stage + 1) / stages;
                    std::string devices, ranks;
                    for (int rank = stage; rank < worldSize(); rank += stages)
                    {
                        devices += (devices.empty() ? "" : ",") + ("cpu:" + std::to_string(rankNodes().at(static_cast<std::size_t>(rank))));
                        ranks += (ranks.empty() ? "" : ",") + std::to_string(rank);
                    }
                    const bool one = ranks.find(',') == std::string::npos;
                    config.domain_definitions.push_back(DomainDefinition::parse("d" + name + "=" + devices +
                        (one ? ";scope=rank_local;owner=" + ranks : ";scope=node_local;ranks=" + ranks)));
                    config.pp_stage_definitions.push_back(PPStageDefinition::parse(
                        name + "=d" + name + ":" + std::to_string(first) + "-" + std::to_string(next - 1)));
                    first = next;
                }
                config.serve_mode = true;
                config.deterministic = false;
                config.batch_size = kSeats;
                config.prefix_cache.enabled = true;
                config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
                config.prefix_cache.block_size = 16;
                config.prefix_cache.ram_budget_bytes = 64u << 20;
                config.prefix_cache.ram_budget_authored = true;
                config.mtp.enabled = GetParam().predictor;
                config.mtp_activation_policy = GetParam().predictor ? MTPActivationPolicy::Enabled : MTPActivationPolicy::Disabled;
                return config;
            }

            static std::size_t tightBudget() { return (12u << 20) / static_cast<unsigned>(worldSize()); }

            /** @brief Run @p root on the first rank while the others follow its commands. */
            template <class Root>
            void serve(const OrchestrationConfig &config, Root root)
            {
                auto runner = TestOrchestrationHelper::create(config);
                ASSERT_NE(runner, nullptr);
                ASSERT_TRUE(runner->initialize()) << runner->lastError();
                runner->setMPICoordinatedMode(true);
                if (worldRank() == runner->coordinatedRootRank())
                {
                    root(*runner);
                    runner->shutdownMPIWorkers();
                }
                else runner->runMPIWorkerLoop();
            }

            std::string directory_;
        };

        std::vector<int32_t> prompt(int length, int salt)
        {
            std::mt19937 random(static_cast<unsigned>(salt));
            std::vector<int32_t> tokens(static_cast<std::size_t>(length));
            for (auto &token : tokens) token = static_cast<int32_t>(random() % kTinyVocabulary);
            return tokens;
        }

        /** @brief Requests of different lengths; some continue an earlier one, some repeat it. */
        std::vector<ServingBatchRequest> conversation()
        {
            std::vector<ServingBatchRequest> requests;
            const auto add = [&](std::vector<int32_t> tokens, int output, float temperature) {
                ServingBatchRequest request;
                request.id = requests.size() + 1;
                request.prompt = std::move(tokens);
                request.max_new_tokens = output;
                request.sampling.temperature = temperature;
                request.sampling.top_k = temperature == 0.0f ? 1 : 40;
                request.sampling.top_p = temperature == 0.0f ? 1.0f : 0.95f;
                request.sampling.seed = static_cast<unsigned int>(100 + request.id);
                requests.push_back(std::move(request));
            };
            const auto shared = prompt(100, 1);
            add(shared, 12, 0.0f);
            add(prompt(7, 2), 20, 0.8f);
            add(prompt(230, 3), 9, 0.0f);
            add(prompt(33, 4), 30, 0.0f);
            auto longer = shared;
            for (const auto token : prompt(37, 5)) longer.push_back(token);
            add(longer, 12, 0.7f);
            add(shared, 15, 0.9f);
            add({shared.begin(), shared.begin() + 53}, 10, 0.0f);
            add(prompt(230, 3), 9, 0.0f);
            add(prompt(17, 6), 5, 0.0f);
            return requests;
        }

        SamplingParams greedy()
        {
            SamplingParams sampling;
            sampling.temperature = 0.0f;
            sampling.top_k = 1;
            return sampling;
        }

        struct Answer
        {
            std::vector<int32_t> tokens;
            int cached = 0;
            bool operator==(const Answer &other) const { return tokens == other.tokens; }
        };

        /** @brief All requests through one session. */
        std::map<std::uint64_t, Answer> together(IOrchestrationRunner &runner, const std::vector<ServingBatchRequest> &requests)
        {
            std::map<std::uint64_t, Answer> answers;
            EXPECT_TRUE(runner.beginServingBatch(kSeats)) << runner.lastError();
            for (const auto &request : requests) EXPECT_TRUE(runner.submitServingRequest(request)) << runner.lastError();
            for (int step = 0; step < 2000 && !runner.servingBatchIdle(); ++step)
                for (const auto &event : runner.stepServingBatch())
                {
                    auto &answer = answers[event.id];
                    answer.tokens.insert(answer.tokens.end(), event.tokens.begin(), event.tokens.end());
                    answer.cached = std::max(answer.cached, event.cached_prompt_tokens);
                    EXPECT_EQ(event.error, "") << event.id;
                }
            EXPECT_TRUE(runner.servingBatchIdle());
            EXPECT_EQ(runner.servingBatchFailure(), "");
            runner.endServingBatch();
            return answers;
        }

        /** @brief Each request alone over the ring cache. */
        std::map<std::uint64_t, Answer> inTurn(IOrchestrationRunner &runner, const std::vector<ServingBatchRequest> &requests)
        {
            std::map<std::uint64_t, Answer> answers;
            for (const auto &request : requests)
            {
                runner.clearCache();
                runner.setSamplingParams(request.sampling);
                EXPECT_TRUE(runner.prefill(request.prompt)) << runner.lastError();
                auto &tokens = answers[request.id].tokens;
                while (tokens.size() < static_cast<std::size_t>(request.max_new_tokens))
                {
                    const auto step = runner.decodeStep();
                    EXPECT_EQ(step.error, "");
                    if (!step.error.empty() || step.tokens.empty()) return answers;
                    tokens.insert(tokens.end(), step.tokens.begin(), step.tokens.end());
                }
            }
            return answers;
        }
    } // namespace

    /** @test Requests that run together, start from shared prefixes, or come again answer as they do in
     * turn over a ring cache. So they do in a pool that holds little more than one context, with a disk
     * tier and without one, and after a restart. */
    TEST_P(ServingOverRanks, AnswersEqualThoseInTurn)
    {
        auto requests = conversation();
        if (GetParam().predictor) // MTP keeps the distribution of a sampled request, not its random numbers.
            for (auto &request : requests) request.sampling = greedy();
        std::map<std::uint64_t, Answer> expected;
        auto ring = config();
        ring.serve_mode = false;
        ring.batch_size = 1;
        ring.prefix_cache.enabled = ring.mtp.enabled = false;
        ring.mtp_activation_policy = MTPActivationPolicy::Disabled;
        serve(ring, [&](IOrchestrationRunner &runner) {
            ASSERT_NE(runner.servingBatchUnsupportedReason(), "") << "the oracle must not run on the pool";
            expected = inTurn(runner, requests);
        });
        enum class Pool { Roomy, Tight, TightWithDisk, Restarted };
        for (const auto pool : {Pool::Roomy, Pool::Tight, Pool::TightWithDisk, Pool::Restarted})
        {
            SCOPED_TRACE(static_cast<int>(pool));
            auto own = config();
            // Room for the longest context and little else.
            if (pool != Pool::Roomy) own.prefix_cache.ram_budget_bytes = tightBudget();
            if (pool >= Pool::TightWithDisk)
            {
                own.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
                own.prefix_cache.disk_dir = directory_ + "/prefixes";
                own.prefix_cache.disk_budget_bytes = 256u << 20;
            }
            serve(own, [&](IOrchestrationRunner &runner) {
                ASSERT_EQ(runner.servingBatchUnsupportedReason(), "");
                ASSERT_EQ(runner.servingBatchCapacity(), kSeats);
                const auto first = together(runner, requests);
                EXPECT_EQ(first, expected);
                if (pool == Pool::Roomy)
                {
                    EXPECT_EQ(first.at(6).cached, 100) << "an exact repeat";
                    EXPECT_GE(first.at(5).cached, 96);
                    EXPECT_EQ(first.at(8).cached, 230);
                }
                if (pool == Pool::Tight) EXPECT_LT(first.at(8).cached, 230) << "the pool had to give up a prompt";
                if (pool == Pool::Restarted) EXPECT_GT(first.at(1).cached, 0) << "an earlier server left prompts on disk";
                // A session ends and another one opens on the same ranks.
                if (pool == Pool::Roomy || pool == Pool::TightWithDisk) EXPECT_EQ(together(runner, requests), expected);
            });
        }
    }

    /** @test Pipeline stages, each with pages and states for its own layers, answer like the same
     * stages over a ring cache. With two stages on three ranks one of them is shared by two. A stage
     * that has only recurrent layers has no pages, and the server says so. */
    TEST_P(ServingOverRanks, PipelineStagesAnswerLikeThoseInTurn)
    {
        const auto requests = conversation();
        const auto plain = [](OrchestrationConfig config) {
            config.mtp.enabled = false;
            config.mtp_activation_policy = MTPActivationPolicy::Disabled;
            return config;
        };
        for (int stages = 2; stages <= worldSize(); ++stages)
        {
            SCOPED_TRACE(stages);
            std::map<std::uint64_t, Answer> expected;
            auto ring = plain(config(stages));
            ring.serve_mode = false;
            ring.batch_size = 1;
            ring.prefix_cache.enabled = false;
            serve(ring, [&](IOrchestrationRunner &runner) {
                ASSERT_NE(runner.servingBatchUnsupportedReason(), "") << "the oracle must not run on the pool";
                expected = inTurn(runner, requests);
            });
            if (GetParam().predictor && stages == 3) // Every third layer has attention, and each stage has two layers.
            {
                serve(plain(config(stages)), [&](IOrchestrationRunner &runner) {
                    EXPECT_EQ(runner.servingBatchUnsupportedReason(),
                        "continuous batching over 3 ranks does not support a pipeline stage without attention layers yet");
                });
                continue;
            }
            for (const bool tight : {false, true})
            {
                auto pool = plain(config(stages));
                if (tight) pool.prefix_cache.ram_budget_bytes = tightBudget();
                serve(pool, [&](IOrchestrationRunner &runner) {
                    ASSERT_EQ(runner.servingBatchUnsupportedReason(), "");
                    const auto answers = together(runner, requests);
                    EXPECT_EQ(answers, expected);
                    if (!tight) EXPECT_EQ(answers.at(8).cached, 230);
                });
            }
        }
    }

    /** @test Ranks may have room for different numbers of pages. All of them then use the smallest
     * pool. A rank that cannot hold one context stops all of them. */
    TEST_P(ServingOverRanks, RanksAgreeOnOnePool)
    {
        auto requests = conversation();
        for (auto &request : requests) request.sampling = greedy();
        std::map<std::uint64_t, Answer> expected;
        serve(config(), [&](IOrchestrationRunner &runner) { expected = together(runner, requests); });
        auto uneven = config();
        uneven.prefix_cache.ram_budget_bytes >>= worldRank();
        serve(uneven, [&](IOrchestrationRunner &runner) { EXPECT_EQ(together(runner, requests), expected); });

        auto impossible = config();
        if (worldRank() == worldSize() - 1) impossible.prefix_cache.ram_budget_bytes = 1u << 20;
        auto runner = TestOrchestrationHelper::create(impossible);
        ASSERT_NE(runner, nullptr);
        EXPECT_FALSE(runner->initialize());
        if (worldRank() != worldSize() - 1)
            EXPECT_NE(runner->lastError().find("another rank cannot hold its part of the KV pool"), std::string::npos)
                << runner->lastError();
    }

    INSTANTIATE_TEST_SUITE_P(Models, ServingOverRanks,
        ::testing::Values(TinyModel{"Qwen3", writeTinyQwen3, 4, false}, TinyModel{"Qwen35", writeTinyQwen35, 6, true}),
        [](const auto &info) { return std::string(info.param.name); });
} // namespace llaminar2::test
