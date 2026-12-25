/**
 * @file Test__MPICoordinatedMode.cpp
 * @brief Unit tests for MPI coordinated mode in OrchestrationRunner
 *
 * Tests the MPI worker loop protocol where the resolved command root publishes
 * metadata to peers. Prompt payloads reach only continuation consumers; expert
 * followers retain their sparse ticket lifecycle without unused token traffic.
 * Sampling checks authenticate the complete law, including prompt repetition,
 * on both the command publisher and worker receiver.
 *
 * Uses a RecordingMPIContext that records all broadcast calls (data + types)
 * so we can verify the protocol without real MPI.
 *
 * @author David Sanftenberg
 * @date April 2026
 */

#include <gtest/gtest.h>
#include "../../SourceShardReader.h"
#include <gmock/gmock.h>

#include "execution/runner/OrchestrationRunner.h"
#include "execution/local_execution/orchestrators/IInferenceRunner.h"
#include "config/OrchestrationConfig.h"
#include "execution/mpi_orchestration/RankExecutionPlan.h"
#include "backends/GlobalDeviceAddress.h"
#include "interfaces/IMPIContext.h"

#include <fstream>
#include <iterator>
#include <limits>
#include <string_view>

using namespace llaminar2;
using namespace testing;

namespace
{

    // =========================================================================
    // RecordingMPIContext — Records broadcast calls for test verification
    // =========================================================================

    /**
     * @brief MPI context mock that records all broadcast data for verification.
     *
     * Unlike the generic MockMPIContext which just counts calls, this mock
     * captures the actual data passed to broadcast_int32() and broadcast()
     * so tests can verify the exact protocol bytes.
     */
    class RecordingMPIContext : public IMPIContext
    {
    public:
        struct BroadcastRecord
        {
            enum class Type
            {
                INT32,
                FLOAT
            };
            Type type;
            std::vector<int32_t> int_data;
            std::vector<float> float_data;
            int root;
        };

        RecordingMPIContext(int rank, int world_size)
            : rank_(rank), world_size_(world_size)
        {
        }

        // Identity
        int rank() const override { return rank_; }
        int world_size() const override { return world_size_; }
        bool is_root() const override { return rank_ == 0; }
        MPI_Comm communicator() const override { return MPI_COMM_NULL; }

        // Broadcast — records data
        void broadcast(float *data, size_t count, int root) const override
        {
            BroadcastRecord rec;
            rec.type = BroadcastRecord::Type::FLOAT;
            rec.float_data.assign(data, data + count);
            rec.root = root;
            broadcasts_.push_back(std::move(rec));
        }

        void broadcast_int32(int32_t *data, size_t count, int root) const override
        {
            BroadcastRecord rec;
            rec.type = BroadcastRecord::Type::INT32;
            rec.int_data.assign(data, data + count);
            rec.root = root;
            broadcasts_.push_back(std::move(rec));
        }

        // Test inspection
        const std::vector<BroadcastRecord> &broadcasts() const { return broadcasts_; }
        size_t broadcastCount() const { return broadcasts_.size(); }
        size_t barrierCount() const { return barrier_count_; }
        void clearRecords() { broadcasts_.clear(); }

        // =====================================================================
        // Remaining IMPIContext stubs (no-ops)
        // =====================================================================

        void barrier() const override { ++barrier_count_; }
        void allreduce_sum(const float *send, float *recv, size_t count) const override
        {
            std::memcpy(recv, send, count * sizeof(float));
        }
        void allreduce_sum_inplace(float *, size_t) const override {}
        void allreduce_q8_1_inplace(Q8_1Block *, size_t) const override {}
        void allreduce_q16_1_inplace(Q16_1Block *, size_t) const override {}
        void allreduce_fp16_inplace(uint16_t *, size_t) const override {}
        void allreduce_bf16_inplace(uint16_t *, size_t) const override {}
        void allgather(const float *send, float *recv, size_t count) const override
        {
            for (int r = 0; r < world_size_; ++r)
                std::memcpy(recv + r * count, send, count * sizeof(float));
        }
        void allgather_bytes(const void *send, void *recv, size_t byte_count) const override
        {
            auto *dst = static_cast<char *>(recv);
            for (int r = 0; r < world_size_; ++r)
                std::memcpy(dst + r * byte_count, send, byte_count);
        }
        void allgatherv_bytes(const void *send, int send_count,
                              void *recv, const int *recv_counts,
                              const int *displs) const override
        {
            auto *dst = static_cast<char *>(recv);
            for (int r = 0; r < world_size_; ++r)
                std::memcpy(dst + displs[r], send, std::min(send_count, recv_counts[r]));
        }
        std::pair<size_t, size_t> get_local_slice(size_t total) const override
        {
            size_t per_rank = total / world_size_;
            return {rank_ * per_rank, per_rank};
        }
        std::pair<size_t, size_t> distribute_rows(size_t total) const override
        {
            return get_local_slice(total);
        }
        void send(const void *, size_t, MPI_Datatype, int, int) const override {}
        void recv(void *, size_t, MPI_Datatype, int, int, MPI_Status *) const override {}
        MPI_Request isend(const void *, size_t, MPI_Datatype, int, int) const override { return MPI_REQUEST_NULL; }
        MPI_Request irecv(void *, size_t, MPI_Datatype, int, int) const override { return MPI_REQUEST_NULL; }
        void wait(MPI_Request *r, MPI_Status *) const override
        {
            if (r)
                *r = MPI_REQUEST_NULL;
        }
        bool test(MPI_Request *r, MPI_Status *) const override
        {
            if (r)
                *r = MPI_REQUEST_NULL;
            return r != nullptr;
        }
        void waitAll(std::vector<MPI_Request> &reqs) const override
        {
            for (auto &r : reqs)
                r = MPI_REQUEST_NULL;
        }
        void probe(int, int, MPI_Status *s) const override
        {
            if (s)
                s->MPI_ERROR = MPI_SUCCESS;
        }
        bool iprobe(int, int, MPI_Status *) const override { return false; }
        void sendFloat(const float *, size_t, int, int) const override {}
        void recvFloat(float *, size_t, int, int, MPI_Status *) const override {}
        void sendBytes(const void *, size_t, int, int) const override {}
        void recvBytes(void *, size_t, int, int, MPI_Status *) const override {}
        int getCount(const MPI_Status &, MPI_Datatype) const override { return 0; }

    private:
        int rank_;
        int world_size_;
        mutable std::vector<BroadcastRecord> broadcasts_;
        mutable size_t barrier_count_{0};
    };

    // =========================================================================
    // MockInferenceRunner — Minimal mock for coordination tests
    // =========================================================================

    class MockInferenceRunner : public IInferenceRunner
    {
    public:
        static constexpr int VOCAB_SIZE = 10;

        MockInferenceRunner()
        {
            logits_.assign(VOCAB_SIZE, -10.0f);
            logits_[3] = 10.0f; // Token 3 is always argmax
        }

        /**
         * @brief Admit response policy in this model-free protocol/sampling witness.
         * @param request Existing immutable admission, including any target-count proof.
         * @return True only for a valid closed program; no QSA/indexer graph exists here.
         */
        bool admitSparseQueryExecutionProgram(const DeviceGenerationAdmissionRequest &request) override
        {
            if (!request.valid()) return false;
            (void)resolveSparseQueryExecutionProgram(request);
            return true;
        }
        /** @brief No query graph policy is retained by this explicit no-consumer witness. */
        void endSparseQueryExecutionProgram() noexcept override {}

        bool forward(const int *tokens, int seq_len) override
        {
            forward_call_count_++;
            last_forward_tokens_.assign(tokens, tokens + seq_len);
            if (throw_on_forward_)
                throw std::runtime_error("Simulated forward failure");
            if (fail_after_n_forwards_ > 0 && forward_call_count_ > fail_after_n_forwards_)
                return false;
            return forward_success_;
        }

        /**
         * @brief Admit positive live prompt extents in the protocol-only witness.
         * @param seq_len Live prompt token count.
         * @return Whether this witness can record the scheduled request.
         */
        bool supportsPrefillChunkSchedule(int seq_len) const override
        {
            return seq_len > 0;
        }

        /**
         * @brief Accept the production prefill entrypoint in this protocol witness.
         * @param tokens Exact unpadded request data to record.
         * @param seq_len Live prompt count.
         * @param policy Scheduling policy, irrelevant to the device-free witness.
         * @param pad_token_id Unused: this witness never adds padded model rows.
         * @param allow_padded_execution Unused: only live tokens are recorded.
         * @return The same injected outcome as the ordinary forward witness.
         */
        bool forwardPrefillChunkSchedule(
            const int *tokens, int seq_len,
            const PrefillChunkSchedulerPolicy &policy, int pad_token_id,
            bool allow_padded_execution) override
        {
            (void)policy;
            (void)pad_token_id;
            (void)allow_padded_execution;
            return forward(tokens, seq_len);
        }

        const float *logits() const override { return logits_.data(); }
        int vocab_size() const override { return VOCAB_SIZE; }
        void clear_cache() override { clear_cache_count_++; }
        bool purgePrefixCache() override
        {
            ++purge_prefix_cache_count_;
            return purge_prefix_cache_success_;
        }
        int get_position() const override { return 0; }
        ExecutionPath executionPath() const override { return ExecutionPath::GRAPH; }
        const char *architecture() const override { return "mock"; }
        int sampleGreedyOnDevice() override
        {
            sample_greedy_on_device_count_++;
            return sample_greedy_on_device_token_;
        }
        bool requiresMPICoordinatedDecodeSampling(const SamplingParams &) const override
        {
            return requires_mpi_coordinated_decode_sampling_;
        }

        bool configureMTPRequestStopTokens(
            const std::vector<int32_t> &stop_tokens) override
        {
            stop_tokens_ = stop_tokens;
            ++configure_stop_tokens_count_;
            return true;
        }

        void setSkipLogitsGatherDecode(bool skip) override
        {
            skip_logits_gather_ = skip;
            skip_logits_calls_++;
        }

        // Test inspection
        int forwardCallCount() const { return forward_call_count_; }
        int clearCacheCount() const { return clear_cache_count_; }
        int purgePrefixCacheCount() const { return purge_prefix_cache_count_; }
        int sampleGreedyOnDeviceCount() const { return sample_greedy_on_device_count_; }
        int skipLogitsCalls() const { return skip_logits_calls_; }
        bool skipLogitsGather() const { return skip_logits_gather_; }
        const std::vector<int> &lastForwardTokens() const { return last_forward_tokens_; }
        const std::vector<int32_t> &stopTokens() const { return stop_tokens_; }
        int configureStopTokensCount() const { return configure_stop_tokens_count_; }

        // Failure injection
        void setForwardSuccess(bool success) { forward_success_ = success; }
        void setThrowOnForward(bool throw_on) { throw_on_forward_ = throw_on; }
        /// Make forward() return false after the Nth successful call
        void setFailAfterNForwards(int n) { fail_after_n_forwards_ = n; }
        void setSampleGreedyOnDeviceToken(int token) { sample_greedy_on_device_token_ = token; }
        void setRequiresMPICoordinatedDecodeSampling(bool required)
        {
            requires_mpi_coordinated_decode_sampling_ = required;
        }
        void setPurgePrefixCacheSuccess(bool success)
        {
            purge_prefix_cache_success_ = success;
        }

    private:
        std::vector<float> logits_;
        int forward_call_count_{0};
        int clear_cache_count_{0};
        int purge_prefix_cache_count_{0};
        int sample_greedy_on_device_count_{0};
        int skip_logits_calls_{0};
        int sample_greedy_on_device_token_{-1};
        bool skip_logits_gather_{false};
        bool forward_success_{true};
        bool throw_on_forward_{false};
        bool requires_mpi_coordinated_decode_sampling_{false};
        bool purge_prefix_cache_success_{true};
        int fail_after_n_forwards_{0}; // 0 = disabled
        std::vector<int> last_forward_tokens_;
        std::vector<int32_t> stop_tokens_;
        int configure_stop_tokens_count_{0};
    };

    // =========================================================================
    // Test Fixture
    // =========================================================================

    class Test__MPICoordinatedMode : public ::testing::Test
    {
    protected:
        /**
         * @brief Create a minimal execution plan for a given rank
         */
        static RankExecutionPlan createPlan(int rank = 0)
        {
            RankExecutionPlan plan;
            plan.rank = rank;
            plan.hostname = "localhost";
            plan.numa_node = 0;
            plan.pp_stage_id = 0;
            plan.first_layer = 0;
            plan.last_layer = 23;
            plan.has_embedding = true;
            plan.has_lm_head = true;
            plan.primary_device = GlobalDeviceAddress::cpu();
            return plan;
        }

        /**
         * @brief Create an OrchestrationRunner with MPI context injected
         *
         * @param mpi_rank Rank to use for the MPI mock
         * @param mpi_world_size World size for the MPI mock
         * @return Tuple of (runner, mock_runner_ptr, recording_mpi_ptr)
         */
        struct RunnerBundle
        {
            std::unique_ptr<OrchestrationRunner> runner;
            MockInferenceRunner *mock_runner;
            RecordingMPIContext *mpi;
        };

        RunnerBundle createRunner(
            int mpi_rank,
            int mpi_world_size,
            int retained_mtp_draft_capacity = 0,
            std::shared_ptr<MoERoutedExpertPlacementPlan> overlay = {})
        {
            auto mock = std::make_unique<MockInferenceRunner>();
            auto *mock_ptr = mock.get();

            auto mpi = std::make_shared<RecordingMPIContext>(mpi_rank, mpi_world_size);
            auto *mpi_ptr = mpi.get();

            OrchestrationConfig config;
            config.device_for_this_rank = GlobalDeviceAddress::cpu();
            config.prefix_cache.enabled = false;
            config.prefix_cache.storage_mode =
                PrefixCacheStorageMode::Disabled;
            config.mtp.graph_capacity_draft_tokens =
                retained_mtp_draft_capacity;
            config.moe_routed_expert_plan = std::move(overlay);

            auto plan = createPlan(mpi_rank);
            plan.runtime.prefix_cache.enabled = false;
            plan.runtime.prefix_cache.storage_mode =
                PrefixCacheStorageMode::Disabled;
            plan.runtime.mtp = config.mtp;

            auto runner = std::make_unique<OrchestrationRunner>(
                std::move(config), plan, std::move(mock), mpi);

            // Set greedy sampling
            SamplingParams greedy;
            greedy.temperature = 0.0f;
            runner->setSamplingParams(greedy);

            // Clear recording from the setSamplingParams call above
            mpi_ptr->clearRecords();

            return {std::move(runner), mock_ptr, mpi_ptr};
        }
    };

    // =========================================================================
    // broadcastCommand() Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, NoBroadcastWhenCoordinatedModeOff)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        // Coordinated mode is OFF by default

        runner->prefill({1, 2, 3});

        // No broadcasts should have occurred
        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    TEST_F(Test__MPICoordinatedMode, NoBroadcastForSingleRank)
    {
        auto [runner, mock, mpi] = createRunner(0, 1);
        runner->setMPICoordinatedMode(true);

        runner->prefill({1, 2, 3});

        // Single rank: no broadcasts needed
        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    // =========================================================================
    // prefill() Coordination Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, PrefillBroadcastsCommandAndTokens)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        std::vector<int32_t> tokens = {10, 20, 30, 40, 50};
        runner->prefill(tokens);

        // Expected broadcasts:
        // 1. Command tag (PREFILL = 3)
        // 2. Typed header: token count plus retired prefill/decode progress
        // 3. Token data (10, 20, 30, 40, 50)
        ASSERT_EQ(mpi->broadcastCount(), 3u);

        // Command tag
        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        ASSERT_EQ(cmd.int_data.size(), 1u);
        EXPECT_EQ(cmd.int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL));

        // Typed prefill command header
        const auto &count = mpi->broadcasts()[1];
        EXPECT_EQ(count.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        EXPECT_THAT(count.int_data, ElementsAre(5, 0, 0));

        // Token data
        const auto &data = mpi->broadcasts()[2];
        EXPECT_EQ(data.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        EXPECT_THAT(data.int_data, ElementsAre(10, 20, 30, 40, 50));
    }

    TEST_F(Test__MPICoordinatedMode, PrefillStillCallsForward)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->prefill({1, 2, 3});

        // Verify forward was called with the tokens
        EXPECT_EQ(mock->forwardCallCount(), 1);
        EXPECT_THAT(mock->lastForwardTokens(), ElementsAre(1, 2, 3));
    }

    // =========================================================================
    // Prompt recipients: ordinary consumers versus expert-only followers
    // =========================================================================

    /** @brief Device-free resolved topology with one continuation and one expert rank. */
    std::shared_ptr<MoERoutedExpertPlacementPlan> promptRecipientOverlay(int root)
    {
        auto overlay = std::make_shared<MoERoutedExpertPlacementPlan>();
        overlay->enabled = true;
        overlay->topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay->continuation_domain = overlay->base_model_domain =
            overlay->shared_expert_domain = "continuation";
        overlay->residency_policy = RoutedExpertResidencyPolicy::StaticById;
        for (int role = 0; role != 2; ++role)
        {
            RoutedExpertDomain domain;
            domain.name = role == 0 ? "continuation" : "experts";
            domain.scope = ExecutionDomainScope::RANK_LOCAL;
            domain.backend = CollectiveBackendType::HOST;
            domain.owner_rank = role == 0 ? root : 1 - root;
            domain.participants = {GlobalDeviceAddress::cpu(domain.owner_rank)};
            overlay->domains.push_back(domain);
            RoutedExpertTier tier;
            tier.name = domain.name;
            tier.domain = domain.name;
            tier.priority = role;
            tier.fallback = role == 1;
            overlay->routed_tiers.push_back(tier);
        }
        return overlay;
    }

    TEST_F(Test__MPICoordinatedMode, ExpertOverlayPrefillPublishesHeaderWithoutUnusedPromptBytes)
    {
        for (int root : {0, 1})
        {
            auto [runner, mock, mpi] = createRunner(root, 2, 0, promptRecipientOverlay(root));
            ASSERT_EQ(runner->coordinatedRootRank(), root);
            runner->setMPICoordinatedMode(true);
            for (std::size_t count : {8192u, 1u, 65u, 3u})
            {
                const std::vector<std::int32_t> prompt(count, 7);
                mpi->clearRecords();
                ASSERT_TRUE(runner->prefill(prompt)) << runner->lastError();
                // The ordinary PREFILL tag and three-word progress header are
                // retained. The sole consumer owns its tokens already.
                ASSERT_EQ(mpi->broadcastCount(), 2u);
                EXPECT_THAT(mpi->broadcasts()[0].int_data, ElementsAre(
                    static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)));
                EXPECT_THAT(mpi->broadcasts()[1].int_data,
                            ElementsAre(static_cast<int32_t>(count), 0, 0));
                EXPECT_EQ(mpi->broadcasts()[0].root, root);
                EXPECT_EQ(mpi->broadcasts()[1].root, root);
                EXPECT_EQ(mock->lastForwardTokens(), prompt);
            }
            EXPECT_EQ(mpi->barrierCount(), 0u);
        }
    }

    TEST(ContinuationRequestGroup, ExpertFollowersNeverAllocateOrReceivePromptPayloads)
    {
        for (int root : {0, 1})
        {
            auto mpi = std::make_shared<RecordingMPIContext>(1 - root, 2);
            ContinuationRequestGroup group(mpi, {root});
            EXPECT_EQ(group.role(), ContinuationRequestGroup::Role::ExpertOnly);
            EXPECT_EQ(group.scope(), ContinuationRequestGroup::Scope::ProcessLocalContinuation);
            for (std::size_t count : {8192u, 1u, 31u})
            {
                const auto tokens = group.receivePrompt(count, root);
                EXPECT_TRUE(tokens.empty());
                EXPECT_EQ(tokens.capacity(), 0u);
            }
            EXPECT_EQ(mpi->broadcastCount(), 0u);
            EXPECT_EQ(mpi->barrierCount(), 0u);
            EXPECT_THROW((void)group.coordinationCommunicator(), std::logic_error);
            EXPECT_THROW(group.publishPrompt(std::vector<int32_t>{1}, root), std::logic_error);
        }
    }

    TEST(ContinuationRequestGroup, InvalidMembershipAndPromptAuthorityFailBeforeTransport)
    {
        auto mpi = std::make_shared<RecordingMPIContext>(0, 3);
        for (const auto &members : std::vector<std::vector<int>>{
                 {}, {-1}, {3}, {0, 0}, {1, 0}, {0, 1, 1}})
            EXPECT_THROW((void)ContinuationRequestGroup(mpi, members), std::invalid_argument);
        ContinuationRequestGroup group(mpi, {0});
        EXPECT_THROW(group.publishPrompt({}, 0), std::invalid_argument);
        EXPECT_THROW(group.publishPrompt(std::vector<int32_t>{1}, 1), std::invalid_argument);
        EXPECT_THROW((void)group.receivePrompt(1, 0), std::logic_error);
        ContinuationRequestGroup excluded(std::make_shared<RecordingMPIContext>(1, 3), {0});
        EXPECT_THROW((void)excluded.receivePrompt(0, 0), std::invalid_argument);
        EXPECT_THROW((void)excluded.receivePrompt(
            static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1u, 0),
            std::invalid_argument);
        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    // =========================================================================
    // decodeStep() Coordination Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, DecodeStepBroadcastsCommand)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        // Prefill first (required before decode)
        runner->prefill({1, 2, 3});
        mpi->clearRecords(); // Clear prefill broadcasts

        runner->decodeStep();

        // First decodeStep after prefill uses prefill logits (no forward call)
        // but still broadcasts DECODE_STEP
        ASSERT_GE(mpi->broadcastCount(), 1u);

        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        ASSERT_EQ(cmd.int_data.size(), 1u);
        EXPECT_EQ(cmd.int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP));
    }

    TEST_F(Test__MPICoordinatedMode, DecodeStepPublishesRootTokenToWorkers)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        // Prefill makes token 3 available from the mock logits.  Coordinated
        // server mode must publish that root-owned sample before rank 0 returns
        // to the command loop, otherwise worker ranks can drift before the next
        // decode/forced-token command.
        ASSERT_TRUE(runner->prefill({1, 2, 3}));
        mpi->clearRecords();

        GenerationResult result = runner->decodeStep();

        ASSERT_TRUE(result.success()) << result.error;
        ASSERT_THAT(result.tokens, ElementsAre(3));
        ASSERT_EQ(mpi->broadcastCount(), 3u);
        EXPECT_EQ(mpi->broadcasts()[0].int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP));
        EXPECT_THAT(mpi->broadcasts()[1].int_data, ElementsAre(0, 0, 0));
        EXPECT_THAT(mpi->broadcasts()[2].int_data, ElementsAre(3));
    }

    TEST_F(Test__MPICoordinatedMode, RootDecodeSamplesWhenWorkerSamplingCollectiveIsDisabled)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);
        mock->setSampleGreedyOnDeviceToken(7);
        mock->setRequiresMPICoordinatedDecodeSampling(false);

        ASSERT_TRUE(runner->prefill({1, 2, 3}));
        mpi->clearRecords();

        GenerationResult result = runner->decodeStep();

        ASSERT_TRUE(result.success()) << result.error;
        // The flag describes worker participation in a sharded sampler; rank
        // zero remains the authoritative sampler for every coordinated decode.
        EXPECT_THAT(result.tokens, ElementsAre(7));
        EXPECT_EQ(mock->sampleGreedyOnDeviceCount(), 1);
        ASSERT_EQ(mpi->broadcastCount(), 3u);
        EXPECT_EQ(mpi->broadcasts()[0].int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP));
        EXPECT_THAT(mpi->broadcasts()[1].int_data, ElementsAre(0, 0, 0));
        EXPECT_THAT(mpi->broadcasts()[2].int_data, ElementsAre(7));
    }

    TEST_F(Test__MPICoordinatedMode, DecodeStepUsesDeviceSamplerWhenCoordinatedSamplingEnabled)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);
        mock->setSampleGreedyOnDeviceToken(7);
        mock->setRequiresMPICoordinatedDecodeSampling(true);

        ASSERT_TRUE(runner->prefill({1, 2, 3}));
        mpi->clearRecords();

        GenerationResult result = runner->decodeStep();

        ASSERT_TRUE(result.success()) << result.error;
        EXPECT_THAT(result.tokens, ElementsAre(7));
        EXPECT_EQ(mock->sampleGreedyOnDeviceCount(), 1);
        ASSERT_EQ(mpi->broadcastCount(), 3u);
        EXPECT_EQ(mpi->broadcasts()[0].int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP));
        EXPECT_THAT(mpi->broadcasts()[1].int_data, ElementsAre(0, 0, 0));
        EXPECT_THAT(mpi->broadcasts()[2].int_data, ElementsAre(7));
    }

    TEST_F(Test__MPICoordinatedMode, ForceDecodeTokenBroadcastsCommandTokenAndFence)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        ASSERT_TRUE(runner->prefill({1, 2, 3}));
        mpi->clearRecords();

        GenerationResult result = runner->forceDecodeToken(90);

        ASSERT_TRUE(result.success()) << result.error;
        ASSERT_THAT(result.tokens, ElementsAre(90));
        ASSERT_EQ(mpi->broadcastCount(), 2u);
        EXPECT_EQ(mpi->broadcasts()[0].int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::FORCE_DECODE_TOKEN));
        EXPECT_THAT(mpi->broadcasts()[1].int_data, ElementsAre(90, 0, 0));
        EXPECT_EQ(mpi->barrierCount(), 1u);
    }

    // =========================================================================
    // clearCache() Coordination Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, ClearCacheBroadcastsCommand)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->clearCache();

        ASSERT_EQ(mpi->broadcastCount(), 1u);

        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        ASSERT_EQ(cmd.int_data.size(), 1u);
        EXPECT_EQ(cmd.int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE));
    }

    TEST_F(Test__MPICoordinatedMode, ClearCacheAlsoCallsRunnerClearCache)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->clearCache();

        EXPECT_EQ(mock->clearCacheCount(), 1);
    }

    TEST_F(Test__MPICoordinatedMode,
           PurgePrefixCacheBroadcastsCommandAndInvokesLocalAuthority)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        ASSERT_TRUE(runner->purgePrefixCache());

        ASSERT_EQ(mpi->broadcastCount(), 1u);
        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.type,
                  RecordingMPIContext::BroadcastRecord::Type::INT32);
        ASSERT_EQ(cmd.int_data.size(), 1u);
        EXPECT_EQ(
            cmd.int_data[0],
            static_cast<int32_t>(
                OrchestrationRunner::MPICommand::PURGE_PREFIX_CACHE));
        EXPECT_EQ(mock->purgePrefixCacheCount(), 1);
    }

    TEST_F(Test__MPICoordinatedMode,
           PurgePrefixCachePropagatesLocalLeaseRejection)
    {
        auto [runner, mock, mpi] = createRunner(0, 1);
        mock->setPurgePrefixCacheSuccess(false);

        EXPECT_FALSE(runner->purgePrefixCache());
        EXPECT_EQ(mock->purgePrefixCacheCount(), 1);
        EXPECT_NE(
            runner->lastError().find("active cache lease"),
            std::string::npos);
    }

    // =========================================================================
    // setSamplingParams() Coordination Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, SetSamplingParamsBroadcastsCommandAndParams)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        SamplingParams params;
        params.temperature = 0.7f;
        params.top_p = 0.9f;
        params.top_k = 40;
        params.seed = 42;
        params.repetition_penalty = 1.1f;

        runner->setSamplingParams(params);

        // Expected: command tag plus all seven fields of the sampling policy.
        ASSERT_EQ(mpi->broadcastCount(), 2u);

        // Command tag
        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::SET_SAMPLING));

        // Params buffer includes multiplicative repetition after additive penalties.
        const auto &data = mpi->broadcasts()[1];
        EXPECT_EQ(data.type, RecordingMPIContext::BroadcastRecord::Type::FLOAT);
        ASSERT_EQ(data.float_data.size(), 7u);
        EXPECT_FLOAT_EQ(data.float_data[0], 0.7f);
        EXPECT_FLOAT_EQ(data.float_data[1], 0.9f);
        EXPECT_FLOAT_EQ(data.float_data[2], 40.0f);
        EXPECT_FLOAT_EQ(data.float_data[3], 42.0f);
        EXPECT_FLOAT_EQ(data.float_data[4], 0.0f);
        EXPECT_FLOAT_EQ(data.float_data[5], 0.0f);
        EXPECT_FLOAT_EQ(data.float_data[6], 1.1f);
    }

    /**
     * @test Regression for 2xCPU OpenCode stochastic server crash:
     *       unseeded stochastic requests (`temperature > 0`, `seed == 0`) must
     *       resolve a fresh non-zero float-exact seed ONCE on root and
     *       broadcast that exact seed to all worker ranks so rank 0 and rank 1
     *       never independently seed `Sampler(0)` from `std::random_device` and
     *       desynchronize MTP draft depths (`MoERankBatchDispatchStage` key mismatch).
     */
    TEST_F(Test__MPICoordinatedMode, SetSamplingResolvesUnseededStochasticEntropyOnceOnRoot)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        SamplingParams stochastic_unseeded;
        stochastic_unseeded.temperature = 0.7f;
        stochastic_unseeded.top_p = 0.95f;
        stochastic_unseeded.top_k = 20;
        stochastic_unseeded.seed = 0;

        runner->setSamplingParams(stochastic_unseeded);

        ASSERT_EQ(mpi->broadcastCount(), 2u);
        const auto &data = mpi->broadcasts()[1];
        EXPECT_EQ(data.type, RecordingMPIContext::BroadcastRecord::Type::FLOAT);
        ASSERT_EQ(data.float_data.size(), 7u);
        const uint64_t broadcast_seed = static_cast<uint64_t>(data.float_data[3]);
        EXPECT_GT(broadcast_seed, 0u);
        EXPECT_LE(broadcast_seed, 0x800000u);
        // Root must install the exact same resolved non-zero seed it broadcast.
        EXPECT_EQ(runner->getSamplingParams().seed, broadcast_seed);
        EXPECT_FLOAT_EQ(static_cast<float>(broadcast_seed), data.float_data[3]);

        // Greedy unseeded requests remain seed=0 unchanged.
        SamplingParams greedy_unseeded;
        greedy_unseeded.temperature = 0.0f;
        greedy_unseeded.seed = 0;
        runner->setSamplingParams(greedy_unseeded);
        ASSERT_EQ(mpi->broadcastCount(), 4u);
        EXPECT_FLOAT_EQ(mpi->broadcasts()[3].float_data[3], 0.0f);
        EXPECT_EQ(runner->getSamplingParams().seed, 0u);
    }

    // =========================================================================
    // setStopTokens() Coordination Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, SetStopTokensBroadcastsCompleteRequestPolicy)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->setStopTokens({151643, 151645});

        ASSERT_EQ(mpi->broadcastCount(), 3u);
        EXPECT_THAT(
            mpi->broadcasts()[0].int_data,
            ElementsAre(static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SET_STOP_TOKENS)));
        EXPECT_THAT(mpi->broadcasts()[1].int_data, ElementsAre(2));
        EXPECT_THAT(mpi->broadcasts()[2].int_data,
                    ElementsAre(151643, 151645));
        EXPECT_THAT(mock->stopTokens(), ElementsAre(151643, 151645));
    }

    TEST_F(Test__MPICoordinatedMode, SetEmptyStopPolicyPublishesZeroCountOnly)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->setStopTokens({});

        ASSERT_EQ(mpi->broadcastCount(), 2u);
        EXPECT_THAT(
            mpi->broadcasts()[0].int_data,
            ElementsAre(static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SET_STOP_TOKENS)));
        EXPECT_THAT(mpi->broadcasts()[1].int_data, ElementsAre(0));
        EXPECT_TRUE(mock->stopTokens().empty());
    }

    // =========================================================================
    // setSkipLogitsGatherDecode() Coordination Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, SkipLogitsDecodeBroadcastsCommandAndValue)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->setSkipLogitsGatherDecode(true);

        // Expected: command tag + int32 value (1)
        ASSERT_EQ(mpi->broadcastCount(), 2u);

        // Command tag
        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::SKIP_LOGITS_DECODE));

        // Value
        const auto &val = mpi->broadcasts()[1];
        EXPECT_EQ(val.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        ASSERT_EQ(val.int_data.size(), 1u);
        EXPECT_EQ(val.int_data[0], 1);
    }

    TEST_F(Test__MPICoordinatedMode, SkipLogitsDecodeBroadcastsFalseValue)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->setSkipLogitsGatherDecode(false);

        ASSERT_EQ(mpi->broadcastCount(), 2u);

        const auto &val = mpi->broadcasts()[1];
        EXPECT_EQ(val.int_data[0], 0);
    }

    // =========================================================================
    // shutdownMPIWorkers() Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, ShutdownMPIWorkersBroadcastsShutdown)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->shutdownMPIWorkers();

        ASSERT_EQ(mpi->broadcastCount(), 1u);

        const auto &cmd = mpi->broadcasts()[0];
        EXPECT_EQ(cmd.type, RecordingMPIContext::BroadcastRecord::Type::INT32);
        ASSERT_EQ(cmd.int_data.size(), 1u);
        EXPECT_EQ(cmd.int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN));
    }

    TEST_F(Test__MPICoordinatedMode, ShutdownSingleRankSendsNoWireCommand)
    {
        auto [runner, mock, mpi] = createRunner(0, 1);
        runner->setMPICoordinatedMode(true);

        runner->shutdownMPIWorkers();

        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    TEST_F(Test__MPICoordinatedMode,
           RetainedRunnerYieldReopensOneCommandChannel)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        ASSERT_TRUE(runner->yieldMPIWorkersForRetainedRunner())
            << runner->lastError();
        ASSERT_EQ(mpi->broadcastCount(), 1u);
        EXPECT_THAT(
            mpi->broadcasts()[0].int_data,
            ElementsAre(static_cast<int32_t>(
                OrchestrationRunner::MPICommand::YIELD_RETAINED_RUNNER)));

        /* The fixture boundary disables command publication while every rank
         * independently installs its next typed request policy. Re-enabling
         * reopens exactly the yielded lifecycle, after which terminal shutdown
         * remains a distinct command. */
        runner->setMPICoordinatedMode(false);
        runner->setMPICoordinatedMode(true);
        runner->shutdownMPIWorkers();

        ASSERT_EQ(mpi->broadcastCount(), 2u);
        EXPECT_THAT(
            mpi->broadcasts()[1].int_data,
            ElementsAre(static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SHUTDOWN)));
    }

    TEST_F(Test__MPICoordinatedMode,
           RetainedRunnerYieldRejectsLiveRequestState)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);
        ASSERT_TRUE(runner->prefill({1, 2, 3}));
        const size_t broadcasts_before_yield = mpi->broadcastCount();

        EXPECT_FALSE(runner->yieldMPIWorkersForRetainedRunner());
        EXPECT_THAT(
            runner->lastError(),
            HasSubstr("request-owned state is reset"));
        EXPECT_EQ(mpi->broadcastCount(), broadcasts_before_yield)
            << "A rejected yield must not publish a partial lifecycle edge";
    }

    TEST_F(Test__MPICoordinatedMode, ShutdownMPIWorkersIsIdempotent)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        // A fixture may close workers explicitly before its runner is
        // destroyed.  The lifecycle-owned shutdown must not send a second
        // command after those workers have already left their receive loop.
        runner->shutdownMPIWorkers();
        runner->shutdownMPIWorkers();

        ASSERT_EQ(mpi->broadcastCount(), 1u);
        EXPECT_EQ(mpi->broadcasts()[0].int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN));
    }

    /** @test Fatal authority cleanup uses the existing terminal command once,
     * including a nonzero original coordinated root. This scripted context
     * grants no model/native execution readiness.
     */
    TEST_F(Test__MPICoordinatedMode, AbortAuthorityPublishesOriginalShutdownExactlyOnce)
    {
        for (const int root : {0, 1})
        {
            auto [runner, mock, mpi] = createRunner(root, 2, 0, promptRecipientOverlay(root));
            ASSERT_EQ(runner->coordinatedRootRank(), root);
            runner->setMPICoordinatedMode(true);
            IOrchestrationRunner &original = *runner;
            EXPECT_NO_THROW(original.abortMPIWorkers("original authority observation failure"));
            EXPECT_NO_THROW(original.abortMPIWorkers("repeated terminal observation"));
            runner->shutdownMPIWorkers();
            ASSERT_EQ(mpi->broadcastCount(), 1u);
            EXPECT_EQ(mpi->broadcasts()[0].root, root);
            EXPECT_THAT(mpi->broadcasts()[0].int_data,
                        ElementsAre(static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)));
            EXPECT_EQ(mpi->barrierCount(), 0u);
            EXPECT_EQ(mock->forwardCallCount(), 0);
        }
    }

    /** @test A follower preserves its original failure and abort authority;
     * it must never enter root-only SHUTDOWN publication or an unrelated wait.
     * MPI_COMM_NULL is the fixture's existing device-free fatal-throw boundary.
     */
    TEST_F(Test__MPICoordinatedMode, AbortFollowerPreservesFailureWithoutRootPublication)
    {
        for (const int root : {0, 1})
        {
            const int follower = 1 - root;
            auto [runner, mock, mpi] = createRunner(follower, 2, 0, promptRecipientOverlay(root));
            ASSERT_EQ(runner->coordinatedRootRank(), root);
            ASSERT_EQ(mpi->communicator(), MPI_COMM_NULL);
            runner->setMPICoordinatedMode(true);
            IOrchestrationRunner &original = *runner;
            const std::string reason = "original rank-" + std::to_string(follower) + " observer failure";
            try
            {
                original.abortMPIWorkers(reason);
                FAIL() << "A failed follower must not return to coordinated work";
            }
            catch (const std::runtime_error &error)
            {
                const std::string diagnostic = error.what();
                EXPECT_THAT(diagnostic, HasSubstr(reason));
                EXPECT_THAT(diagnostic, HasSubstr("rank " + std::to_string(follower)));
                EXPECT_THAT(diagnostic, HasSubstr("coordinated cancellation"));
                EXPECT_THAT(diagnostic, HasSubstr("further collective order is indeterminate"));
                EXPECT_THAT(diagnostic, Not(HasSubstr("Only the coordinated root")));
            }
            EXPECT_EQ(mpi->broadcastCount(), 0u);
            EXPECT_EQ(mpi->barrierCount(), 0u);
            EXPECT_EQ(mock->forwardCallCount(), 0);
        }
    }

    TEST_F(Test__MPICoordinatedMode,
           RootRejectsRequestResetAfterWorkerShutdown)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->shutdownMPIWorkers();
        ASSERT_EQ(mpi->broadcastCount(), 1u);

        EXPECT_THROW(runner->clearCache(), AssertionError);
        EXPECT_EQ(mpi->broadcastCount(), 1u)
            << "A rejected post-shutdown reset must not publish another command";
        EXPECT_EQ(mock->clearCacheCount(), 0)
            << "A rejected post-shutdown reset must not mutate root-local state";
    }

    TEST_F(Test__MPICoordinatedMode,
           ShutdownPublishesTerminalAdmissionBeforeCollectiveDrain)
    {
        /* This is an architecture sanitizer for a real MPI deadlock: worker
         * ranks block in the command Bcast, so the root cannot enter a
         * maintenance Barrier until SHUTDOWN has released that receive. The
         * runtime test above proves wire identity and this source invariant
         * locks down the otherwise unobservable cross-component ordering. */
        const std::string text = llaminar2::test_support::readSourceFileOrFamily(
            LLAMINAR_ORCHESTRATION_RUNNER_SOURCE);
        ASSERT_FALSE(text.empty());
        const auto function_begin = text.find(
            "void OrchestrationRunner::shutdownMPIWorkers()");
        ASSERT_NE(function_begin, std::string::npos);
        const auto function_end = text.find(
            "[[noreturn]] void OrchestrationRunner::terminateFailedMPIWorkerCommand",
            function_begin);
        ASSERT_NE(function_end, std::string::npos);
        const std::string_view body(
            text.data() + function_begin,
            function_end - function_begin);
        const auto publish = body.find(
            "broadcastCommand(MPICommand::SHUTDOWN);");
        const auto drain = body.find(
            "shutdownMoEExpertOverlayResidencyMaintenance(",
            publish);
        const auto terminal_drain_intent = body.find(
            "MoEOverlayMaintenanceDrainIntent::TerminalContextSeal",
            drain);
        ASSERT_NE(publish, std::string_view::npos);
        ASSERT_NE(drain, std::string_view::npos);
        ASSERT_NE(terminal_drain_intent, std::string_view::npos);
        EXPECT_LT(publish, drain)
            << "Barrier-before-Bcast mismatches the root maintenance drain "
               "against the worker command receive and deadlocks teardown";
        EXPECT_LT(drain, terminal_drain_intent)
            << "Terminal shutdown must name the terminal context-seal drain "
               "rather than relying on an implicit maintenance policy";
    }

    TEST_F(Test__MPICoordinatedMode,
           SingleRankTerminalAdmissionStillDrainsResidencyMaintenance)
    {
        /* A one-rank topology has no command wire to observe, so lock down the
         * lifecycle edge structurally. Real device integration independently
         * proves that this drain retires old banks and recycles live slots. */
        const std::string text = llaminar2::test_support::readSourceFileOrFamily(
            LLAMINAR_ORCHESTRATION_RUNNER_SOURCE);
        ASSERT_FALSE(text.empty());
        const auto function_begin = text.find(
            "void OrchestrationRunner::shutdownMPIWorkers()");
        ASSERT_NE(function_begin, std::string::npos);
        const auto function_end = text.find(
            "[[noreturn]] void OrchestrationRunner::terminateFailedMPIWorkerCommand",
            function_begin);
        ASSERT_NE(function_end, std::string::npos);
        const std::string_view body(
            text.data() + function_begin,
            function_end - function_begin);
        const auto single_rank_branch = body.find(
            "if (!mpi_ctx_ || mpi_ctx_->world_size() <= 1)");
        const auto local_drain = body.find(
            "shutdownMoEExpertOverlayResidencyMaintenance(",
            single_rank_branch);
        const auto terminal_drain_intent = body.find(
            "MoEOverlayMaintenanceDrainIntent::TerminalContextSeal",
            local_drain);
        const auto multi_rank_authority_check = body.find(
            "if (mpi_ctx_->rank() != mpi_coordinated_root_rank_)",
            single_rank_branch);
        ASSERT_NE(single_rank_branch, std::string_view::npos);
        ASSERT_NE(local_drain, std::string_view::npos);
        ASSERT_NE(terminal_drain_intent, std::string_view::npos);
        ASSERT_NE(multi_rank_authority_check, std::string_view::npos);
        EXPECT_LT(single_rank_branch, local_drain);
        EXPECT_LT(local_drain, terminal_drain_intent);
        EXPECT_LT(terminal_drain_intent, multi_rank_authority_check);
        EXPECT_LT(local_drain, multi_rank_authority_check)
            << "Single-rank terminal admission returned before draining the "
               "model-lifetime residency service";
    }

    // =========================================================================
    // runMPIWorkerLoop() Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, WorkerLoopReturnsImmediatelyForRank0)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        // Should return immediately without hanging
        runner->runMPIWorkerLoop();

        // No broadcasts from the worker side
        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopReturnsForNullMPIContext)
    {
        // Create runner without MPI context (nullptr)
        auto mock = std::make_unique<MockInferenceRunner>();
        OrchestrationConfig config;
        config.device_for_this_rank = GlobalDeviceAddress::cpu();
        auto plan = createPlan(0);

        auto runner = std::make_unique<OrchestrationRunner>(
            std::move(config), plan, std::move(mock));

        // Should not hang or crash
        runner->runMPIWorkerLoop();
    }

    // =========================================================================
    // Coordinated Mode Toggle Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, CoordinatedModeCanBeToggled)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);

        // Off by default
        runner->clearCache();
        EXPECT_EQ(mpi->broadcastCount(), 0u);

        // Turn on
        runner->setMPICoordinatedMode(true);
        runner->clearCache();
        EXPECT_EQ(mpi->broadcastCount(), 1u);
        mpi->clearRecords();

        // Turn off
        runner->setMPICoordinatedMode(false);
        runner->clearCache();
        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    // =========================================================================
    // Full Sequence Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, TypicalServerSequenceBroadcastsCorrectly)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        // Simulate a typical server request sequence:
        // 1. Set sampling params
        // 2. Clear cache
        // 3. Prefill
        // 4. Decode step
        // 5. Decode step

        SamplingParams params;
        params.temperature = 0.8f;
        runner->setSamplingParams(params);

        runner->clearCache();
        runner->prefill({100, 200, 300});
        runner->decodeStep();

        mpi->clearRecords();
        runner->decodeStep();

        // Second decode step should broadcast DECODE_STEP command
        ASSERT_GE(mpi->broadcastCount(), 1u);
        EXPECT_EQ(mpi->broadcasts()[0].int_data[0],
                  static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP));
    }

    TEST_F(Test__MPICoordinatedMode, AllBroadcastsUseRoot0)
    {
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        runner->clearCache();
        runner->prefill({1, 2, 3});
        runner->setSamplingParams({});

        // Every broadcast should have root=0
        for (size_t i = 0; i < mpi->broadcastCount(); ++i)
        {
            EXPECT_EQ(mpi->broadcasts()[i].root, 0)
                << "Broadcast at index " << i << " has wrong root";
        }
    }

    // =========================================================================
    // Non-Root Rank Does Not Broadcast
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, NonRootRankDoesNotBroadcastOnPrefill)
    {
        // Create a runner as rank 1 (non-root)
        auto [runner, mock, mpi] = createRunner(1, 2);
        runner->setMPICoordinatedMode(true);

        // Non-root calling prefill should NOT broadcast (only rank 0 broadcasts)
        runner->prefill({1, 2, 3});

        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    TEST_F(Test__MPICoordinatedMode, NonRootRankDoesNotBroadcastOnClearCache)
    {
        auto [runner, mock, mpi] = createRunner(1, 2);
        runner->setMPICoordinatedMode(true);

        runner->clearCache();

        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    // =========================================================================
    // ScriptedMPIContext — Feeds pre-recorded data for worker loop tests
    // =========================================================================

    /**
     * @brief MPI context that replays a scripted sequence of broadcasts.
     *
     * Used to test runMPIWorkerLoop() without real MPI. Each call to
     * broadcast_int32() or broadcast() pops the next scripted response
     * and writes it into the caller's buffer (simulating rank 0 data).
     *
     * Also records all calls for verification of outgoing broadcasts.
     */
    class ScriptedMPIContext : public IMPIContext
    {
    public:
        struct ScriptEntry
        {
            enum class Type
            {
                INT32,
                FLOAT
            };
            Type type;
            std::vector<int32_t> int_data;
            std::vector<float> float_data;
        };

        ScriptedMPIContext(int rank, int world_size)
            : rank_(rank), world_size_(world_size)
        {
        }

        /// Add a scripted int32 broadcast response
        void scriptInt32(std::initializer_list<int32_t> data)
        {
            ScriptEntry e;
            e.type = ScriptEntry::Type::INT32;
            e.int_data = data;
            script_.push_back(std::move(e));
        }

        /** @brief Add an exact previously recorded int32 payload. */
        void scriptInt32(const std::vector<int32_t> &data)
        {
            ScriptEntry e;
            e.type = ScriptEntry::Type::INT32;
            e.int_data = data;
            script_.push_back(std::move(e));
        }

        /// Add a scripted float broadcast response
        void scriptFloat(std::initializer_list<float> data)
        {
            ScriptEntry e;
            e.type = ScriptEntry::Type::FLOAT;
            e.float_data = data;
            script_.push_back(std::move(e));
        }

        // Identity
        int rank() const override { return rank_; }
        int world_size() const override { return world_size_; }
        bool is_root() const override { return rank_ == 0; }
        MPI_Comm communicator() const override { return MPI_COMM_NULL; }

        // Broadcast — replays scripted data
        void broadcast(float *data, size_t count, int root) const override
        {
            (void)root;
            if (script_pos_ < script_.size())
            {
                const auto &entry = script_[script_pos_++];
                size_t to_copy = std::min(count, entry.float_data.size());
                std::memcpy(data, entry.float_data.data(), to_copy * sizeof(float));
            }
            broadcast_count_++;
        }

        void broadcast_int32(int32_t *data, size_t count, int root) const override
        {
            (void)root;
            if (script_pos_ < script_.size())
            {
                const auto &entry = script_[script_pos_++];
                size_t to_copy = std::min(count, entry.int_data.size());
                std::memcpy(data, entry.int_data.data(), to_copy * sizeof(int32_t));
            }
            broadcast_count_++;
        }

        size_t broadcastCount() const { return broadcast_count_; }
        size_t scriptPosition() const { return script_pos_; }
        size_t scriptSize() const { return script_.size(); }
        size_t barrierCount() const { return barrier_count_; }

        // Remaining stubs (same as RecordingMPIContext)
        void barrier() const override { ++barrier_count_; }
        void allreduce_sum(const float *send, float *recv, size_t count) const override
        {
            std::memcpy(recv, send, count * sizeof(float));
        }
        void allreduce_sum_inplace(float *, size_t) const override {}
        void allreduce_q8_1_inplace(Q8_1Block *, size_t) const override {}
        void allreduce_q16_1_inplace(Q16_1Block *, size_t) const override {}
        void allreduce_fp16_inplace(uint16_t *, size_t) const override {}
        void allreduce_bf16_inplace(uint16_t *, size_t) const override {}
        void allgather(const float *send, float *recv, size_t count) const override
        {
            for (int r = 0; r < world_size_; ++r)
                std::memcpy(recv + r * count, send, count * sizeof(float));
        }
        void allgather_bytes(const void *send, void *recv, size_t byte_count) const override
        {
            auto *dst = static_cast<char *>(recv);
            for (int r = 0; r < world_size_; ++r)
                std::memcpy(dst + r * byte_count, send, byte_count);
        }
        void allgatherv_bytes(const void *send, int send_count,
                              void *recv, const int *recv_counts,
                              const int *displs) const override
        {
            auto *dst = static_cast<char *>(recv);
            for (int r = 0; r < world_size_; ++r)
                std::memcpy(dst + displs[r], send, std::min(send_count, recv_counts[r]));
        }
        std::pair<size_t, size_t> get_local_slice(size_t total) const override
        {
            size_t per_rank = total / world_size_;
            return {rank_ * per_rank, per_rank};
        }
        std::pair<size_t, size_t> distribute_rows(size_t total) const override
        {
            return get_local_slice(total);
        }
        void send(const void *, size_t, MPI_Datatype, int, int) const override {}
        void recv(void *, size_t, MPI_Datatype, int, int, MPI_Status *) const override {}
        MPI_Request isend(const void *, size_t, MPI_Datatype, int, int) const override { return MPI_REQUEST_NULL; }
        MPI_Request irecv(void *, size_t, MPI_Datatype, int, int) const override { return MPI_REQUEST_NULL; }
        void wait(MPI_Request *r, MPI_Status *) const override
        {
            if (r)
                *r = MPI_REQUEST_NULL;
        }
        bool test(MPI_Request *r, MPI_Status *) const override
        {
            if (r)
                *r = MPI_REQUEST_NULL;
            return r != nullptr;
        }
        void waitAll(std::vector<MPI_Request> &reqs) const override
        {
            for (auto &r : reqs)
                r = MPI_REQUEST_NULL;
        }
        void probe(int, int, MPI_Status *s) const override
        {
            if (s)
                s->MPI_ERROR = MPI_SUCCESS;
        }
        bool iprobe(int, int, MPI_Status *) const override { return false; }
        void sendFloat(const float *, size_t, int, int) const override {}
        void recvFloat(float *, size_t, int, int, MPI_Status *) const override {}
        void sendBytes(const void *, size_t, int, int) const override {}
        void recvBytes(void *, size_t, int, int, MPI_Status *) const override {}
        int getCount(const MPI_Status &, MPI_Datatype) const override { return 0; }

    private:
        int rank_;
        int world_size_;
        mutable std::vector<ScriptEntry> script_;
        mutable size_t script_pos_{0};
        mutable size_t broadcast_count_{0};
        mutable size_t barrier_count_{0};
    };

    // =========================================================================
    // Helper: Create a worker runner with scripted MPI
    // =========================================================================

    struct WorkerBundle
    {
        std::unique_ptr<OrchestrationRunner> runner;
        MockInferenceRunner *mock_runner;
        ScriptedMPIContext *mpi;
    };

    static WorkerBundle createWorkerRunner(
        std::shared_ptr<ScriptedMPIContext> scripted_mpi,
        int retained_mtp_draft_capacity = 0)
    {
        auto mock = std::make_unique<MockInferenceRunner>();
        auto *mock_ptr = mock.get();
        auto *mpi_ptr = scripted_mpi.get();

        OrchestrationConfig config;
        config.device_for_this_rank = GlobalDeviceAddress::cpu();
        config.prefix_cache.enabled = false;
        config.prefix_cache.storage_mode =
            PrefixCacheStorageMode::Disabled;
        config.mtp.graph_capacity_draft_tokens =
            retained_mtp_draft_capacity;

        RankExecutionPlan plan;
        plan.rank = scripted_mpi->rank();
        plan.hostname = "localhost";
        plan.numa_node = 0;
        plan.pp_stage_id = 0;
        plan.first_layer = 0;
        plan.last_layer = 23;
        plan.has_embedding = true;
        plan.has_lm_head = true;
        plan.primary_device = GlobalDeviceAddress::cpu();
        plan.runtime.prefix_cache.enabled = false;
        plan.runtime.prefix_cache.storage_mode =
            PrefixCacheStorageMode::Disabled;
        plan.runtime.mtp = config.mtp;

        auto runner = std::make_unique<OrchestrationRunner>(
            std::move(config), plan, std::move(mock), scripted_mpi);
        /*
         * Server/interactive modes enable coordinated mode before calling the
         * worker loop.  Keep this helper aligned with that production contract
         * so worker tests exercise decode token publication and forced-token
         * fences instead of the standalone rank path.
         */
        runner->setMPICoordinatedMode(true);

        return {std::move(runner), mock_ptr, mpi_ptr};
    }

    // =========================================================================
    // Worker Loop Dispatch Tests
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode,
           TypedMTPRequestPolicyRoundTripsExactlyFromRootToWorker)
    {
        auto root = createRunner(
            /*mpi_rank=*/0,
            /*mpi_world_size=*/2,
            /*retained_mtp_draft_capacity=*/15);
        root.runner->setMPICoordinatedMode(true);

        MTPRequestPolicy policy;
        policy.enabled = true;
        policy.draft_tokens = 7;
        policy.verify_mode = MTPVerifyMode::SpeculativeSampling;
        policy.require_terminal_hidden_for_full_hit = false;
        policy.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        policy.depth_policy.backend = MTPDepthPolicyBackend::ROCm;
        policy.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
        policy.depth_policy.min_depth = 1;
        policy.depth_policy.max_depth = 15;
        policy.depth_policy.initial_depth = 7;
        policy.depth_policy.window_size = 19;
        policy.depth_policy.min_samples = 5;
        policy.depth_policy.cooldown_steps = 2;
        policy.depth_policy.promote_consecutive_windows = 4;
        policy.depth_policy.use_generated_policy = false;
        policy.depth_policy.promote_full_accept_rate = 0.987654321012345;
        policy.depth_policy.demote_zero_accept_rate = 0.234567890123456;
        policy.depth_policy.demote_acceptance_rate = 0.543210987654321;

        ASSERT_TRUE(root.runner->configureMTPRequestPolicy(policy))
            << root.runner->lastError();
        ASSERT_EQ(root.mpi->broadcastCount(), 2u);
        ASSERT_THAT(
            root.mpi->broadcasts()[0].int_data,
            ElementsAre(static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SET_MTP_REQUEST_POLICY)));
        ASSERT_EQ(root.mpi->broadcasts()[1].int_data.size(), 23u);

        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32(
            {static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SET_MTP_REQUEST_POLICY)});
        scripted->scriptInt32(root.mpi->broadcasts()[1].int_data);
        scripted->scriptInt32(
            {static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SHUTDOWN)});
        auto worker = createWorkerRunner(
            scripted,
            /*retained_mtp_draft_capacity=*/15);
        worker.runner->runMPIWorkerLoop();

        const MTPRequestPolicy installed =
            worker.runner->mtpRequestPolicy();
        EXPECT_EQ(installed.enabled, policy.enabled);
        EXPECT_EQ(installed.draft_tokens, policy.draft_tokens);
        EXPECT_EQ(installed.verify_mode, policy.verify_mode);
        EXPECT_EQ(
            installed.require_terminal_hidden_for_full_hit,
            policy.require_terminal_hidden_for_full_hit);
        EXPECT_EQ(installed.depth_policy.mode, policy.depth_policy.mode);
        EXPECT_EQ(installed.depth_policy.backend, policy.depth_policy.backend);
        EXPECT_EQ(
            installed.depth_policy.model_class,
            policy.depth_policy.model_class);
        EXPECT_EQ(installed.depth_policy.min_depth, policy.depth_policy.min_depth);
        EXPECT_EQ(installed.depth_policy.max_depth, policy.depth_policy.max_depth);
        EXPECT_EQ(
            installed.depth_policy.initial_depth,
            policy.depth_policy.initial_depth);
        EXPECT_EQ(installed.depth_policy.window_size, policy.depth_policy.window_size);
        EXPECT_EQ(installed.depth_policy.min_samples, policy.depth_policy.min_samples);
        EXPECT_EQ(
            installed.depth_policy.cooldown_steps,
            policy.depth_policy.cooldown_steps);
        EXPECT_EQ(
            installed.depth_policy.promote_consecutive_windows,
            policy.depth_policy.promote_consecutive_windows);
        EXPECT_EQ(
            installed.depth_policy.use_generated_policy,
            policy.depth_policy.use_generated_policy);
        EXPECT_DOUBLE_EQ(
            installed.depth_policy.promote_full_accept_rate,
            policy.depth_policy.promote_full_accept_rate);
        EXPECT_EQ(
            installed.depth_policy.demote_zero_accept_rate,
            policy.depth_policy.demote_zero_accept_rate);
        EXPECT_DOUBLE_EQ(
            installed.depth_policy.demote_acceptance_rate,
            policy.depth_policy.demote_acceptance_rate);
        EXPECT_EQ(scripted->scriptPosition(), scripted->scriptSize());
    }

    TEST_F(Test__MPICoordinatedMode,
           WorkerRetainedYieldCanEnterASecondSession)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32(
            {static_cast<int32_t>(
                OrchestrationRunner::MPICommand::YIELD_RETAINED_RUNNER)});
        scripted->scriptInt32(
            {static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();
        EXPECT_EQ(mpi->scriptPosition(), 1u);

        runner->setMPICoordinatedMode(false);
        runner->setMPICoordinatedMode(true);
        runner->runMPIWorkerLoop();
        EXPECT_EQ(mpi->scriptPosition(), mpi->scriptSize());
    }

    /** @brief Automatic intent and explicit zero survive root/follower admission. */
    TEST_F(Test__MPICoordinatedMode, TypedMTPRequestPolicyPreservesAutomaticThreshold)
    {
        for (const auto threshold : {std::optional<double>{}, std::optional<double>{0.0},
                                    std::optional<double>{0.30}})
        {
            auto root = createRunner(/*mpi_rank=*/0, /*mpi_world_size=*/2,
                                     /*retained_mtp_draft_capacity=*/15);
            root.runner->setMPICoordinatedMode(true);
            MTPRequestPolicy policy;
            policy.enabled = true;
            policy.draft_tokens = 15;
            policy.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
            policy.depth_policy.demote_zero_accept_rate = threshold;
            ASSERT_TRUE(root.runner->configureMTPRequestPolicy(policy));
            ASSERT_EQ(root.mpi->broadcasts().size(), 2u);
            auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
            scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SET_MTP_REQUEST_POLICY)});
            scripted->scriptInt32(root.mpi->broadcasts()[1].int_data);
            scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});
            auto worker = createWorkerRunner(scripted, /*retained_mtp_draft_capacity=*/15);
            worker.runner->runMPIWorkerLoop();
            EXPECT_EQ(worker.runner->mtpRequestPolicy().depth_policy.demote_zero_accept_rate, threshold);
            EXPECT_EQ(scripted->scriptPosition(), scripted->scriptSize());
        }
    }

    /** @brief An automatic threshold cannot hide stale explicit wire bytes. */
    TEST_F(Test__MPICoordinatedMode, TypedMTPRequestPolicyRejectsMalformedAutomaticThreshold)
    {
        auto root = createRunner(/*mpi_rank=*/0, /*mpi_world_size=*/2,
                                 /*retained_mtp_draft_capacity=*/15);
        root.runner->setMPICoordinatedMode(true);
        MTPRequestPolicy policy;
        policy.enabled = true;
        policy.draft_tokens = 15;
        policy.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        ASSERT_TRUE(root.runner->configureMTPRequestPolicy(policy));
        for (const std::size_t offset : {18u, 22u})
        {
            auto malformed = root.mpi->broadcasts()[1].int_data;
            malformed[offset] = 2;
            auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
            scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SET_MTP_REQUEST_POLICY)});
            scripted->scriptInt32(malformed);
            auto worker = createWorkerRunner(scripted, /*retained_mtp_draft_capacity=*/15);
            EXPECT_THROW(worker.runner->runMPIWorkerLoop(), std::runtime_error);
            EXPECT_FALSE(worker.runner->mtpRequestPolicy().enabled);
        }
    }

    /**
     * @brief A malformed policy frame is terminal for a coordinated follower.
     *
     * Continuing after an unknown wire version could leave ranks selecting
     * different retained graph families. The scripted context has no live MPI
     * communicator, so the production fatal path throws instead of aborting
     * the test process.
     */
    TEST_F(Test__MPICoordinatedMode,
           TypedMTPRequestPolicyRejectsUnknownWireVersionFatally)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32(
            {static_cast<int32_t>(
                OrchestrationRunner::MPICommand::SET_MTP_REQUEST_POLICY)});
        std::vector<int32_t> malformed(23u, 0);
        malformed[0] = 99;
        scripted->scriptInt32(malformed);

        auto worker = createWorkerRunner(
            scripted,
            /*retained_mtp_draft_capacity=*/15);
        EXPECT_THROW(worker.runner->runMPIWorkerLoop(), std::runtime_error);
        EXPECT_FALSE(worker.runner->mtpRequestPolicy().enabled);
        EXPECT_EQ(scripted->scriptPosition(), scripted->scriptSize());
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopDispatchesClearCache)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_EQ(mock->clearCacheCount(), 1);
    }

    TEST_F(Test__MPICoordinatedMode,
           WorkerShutdownClosesLocalRequestAdmission)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32(
            {static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_THROW(runner->clearCache(), AssertionError);
        EXPECT_EQ(mock->clearCacheCount(), 0)
            << "A follower cannot mutate request state after leaving its loop";
        EXPECT_EQ(mpi->scriptPosition(), 1u)
            << "No command receive may occur after terminal SHUTDOWN";
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopDispatchesPrefill)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        // PREFILL command
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        // Token count plus retired prefill/decode progress
        scripted->scriptInt32({3, 0, 0});
        // Token data
        scripted->scriptInt32({100, 200, 300});
        // SHUTDOWN
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_EQ(mock->forwardCallCount(), 1);
        EXPECT_THAT(mock->lastForwardTokens(), ElementsAre(100, 200, 300));
    }

    TEST_F(
        Test__MPICoordinatedMode,
        WorkerPrefillActivatesExpertOverlayDemandBeforeFollowerTickets)
    {
        /*
         * The injected runner seam does not materialize a physical
         * ExpertOverlay authority. Lock down the command wiring structurally;
         * authority and histogram transition semantics have their own
         * device-free tests, while production parity proves this exact branch
         * with a retained transaction follower and real weights.
         */
        const std::string text = llaminar2::test_support::readSourceFileOrFamily(
            LLAMINAR_ORCHESTRATION_RUNNER_SOURCE);
        ASSERT_FALSE(text.empty());
        const auto prefill_case = text.find("case MPICommand::PREFILL:");
        ASSERT_NE(prefill_case, std::string::npos);
        const auto next_case = text.find(
            "case MPICommand::DECODE_STEP:", prefill_case);
        ASSERT_NE(next_case, std::string::npos);
        const std::string_view body(
            text.data() + prefill_case,
            next_case - prefill_case);
        const auto activation = body.find(
            "activateMoEOverlayDemandAtRequestBoundary()");
        const auto follower = body.find(
            "if (moe_overlay_inference_transaction_follower_)");
        const auto ticket = body.find("->runOneCommand()", follower);
        ASSERT_NE(activation, std::string_view::npos);
        ASSERT_NE(follower, std::string_view::npos);
        ASSERT_NE(ticket, std::string_view::npos);
        EXPECT_LT(activation, follower);
        EXPECT_LT(activation, ticket)
            << "A remote ExpertOverlay request must leave certification "
               "quarantine before its first retained graph ticket executes";
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopDispatchesDecodeStep)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        // Prefill first so decode has state
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({1, 0, 0});
        scripted->scriptInt32({42});
        // First decode: consumes prefill logits (no forward)
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({7}); // root-published token for next decode
        // Second decode: must call forward
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({8}); // root-published token before shutdown
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        // Prefill = 1 forward, first decode skips (prefill logits),
        // second decode = 1 forward. Total: 2.
        EXPECT_EQ(mock->forwardCallCount(), 2);
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopUsesRootPublishedTokenForNextDecode)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({1, 0, 0});
        scripted->scriptInt32({42});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({777}); // authoritative root sample
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({778});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_EQ(mock->forwardCallCount(), 2);
        EXPECT_THAT(mock->lastForwardTokens(), ElementsAre(777));
        EXPECT_EQ(mpi->scriptPosition(), mpi->scriptSize());
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopDispatchesSetSampling)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SET_SAMPLING)});
        scripted->scriptFloat({0.7f, 0.9f, 40.0f, 42.0f, 0.0f, 0.0f, 1.1f});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        // Verify sampling params were actually applied to the runner
        auto params = runner->getSamplingParams();
        EXPECT_FLOAT_EQ(params.temperature, 0.7f);
        EXPECT_FLOAT_EQ(params.top_p, 0.9f);
        EXPECT_EQ(params.top_k, 40);
        EXPECT_EQ(params.seed, 42u);
        EXPECT_FLOAT_EQ(params.repetition_penalty, 1.1f);
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopInstallsRootStopPolicyBeforeInference)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(
            OrchestrationRunner::MPICommand::SET_STOP_TOKENS)});
        scripted->scriptInt32({2});
        scripted->scriptInt32({151643, 151645});
        scripted->scriptInt32({static_cast<int32_t>(
            OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_THAT(mock->stopTokens(), ElementsAre(151643, 151645));
        EXPECT_EQ(mock->configureStopTokensCount(), 1);
        EXPECT_EQ(mpi->scriptPosition(), mpi->scriptSize());
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopRejectsMalformedNegativeStopCount)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(
            OrchestrationRunner::MPICommand::SET_STOP_TOKENS)});
        scripted->scriptInt32({-1});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);

        EXPECT_THROW(runner->runMPIWorkerLoop(), std::runtime_error);
        EXPECT_TRUE(mock->stopTokens().empty());
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopDispatchesSkipLogitsDecode)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SKIP_LOGITS_DECODE)});
        scripted->scriptInt32({1}); // skip = true
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_TRUE(mock->skipLogitsGather());
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopHandlesMultipleCommands)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        // Typical server sequence: clear → set sampling → prefill → decode → decode → shutdown
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SET_SAMPLING)});
        scripted->scriptFloat({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}); // greedy params
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({2, 0, 0}); // token count and retired progress
        scripted->scriptInt32({10, 20}); // tokens
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({30}); // root-published token
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({31}); // root-published token
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        EXPECT_EQ(mock->clearCacheCount(), 1);
        // Prefill calls forward once. First decode uses cached prefill logits.
        // Second decode calls forward again. Total: 2 forward calls.
        EXPECT_EQ(mock->forwardCallCount(), 2);
        EXPECT_EQ(mpi->scriptPosition(), mpi->scriptSize()); // All script entries consumed
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopAbortsOnUnknownCommand)
    {
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({999}); // Unknown command
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);

        // A command tag disagreement means rank schedules can no longer be
        // proven equivalent. The test communicator throws instead of aborting
        // a process, and the following SHUTDOWN must remain unread.
        EXPECT_THROW(runner->runMPIWorkerLoop(), std::runtime_error);
        EXPECT_EQ(mpi->scriptPosition(), 1u);
    }

    // =========================================================================
    // Error / Exception Handling — Fail Fast Before Rank Desynchronization
    // =========================================================================

    TEST_F(Test__MPICoordinatedMode, PrefillFailureStillCompletesProtocol)
    {
        // Scenario: Rank 0 broadcasts PREFILL + tokens, then forward() fails.
        // The broadcast has already been sent, so worker ranks received the
        // tokens and called their own prefill(). The protocol remains in sync
        // because the broadcast was completed before the forward error.
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        // Make forward fail
        mock->setForwardSuccess(false);

        bool success = runner->prefill({7, 8, 9});

        // Prefill should fail
        EXPECT_FALSE(success);

        // But the protocol broadcasts should have completed (3 broadcasts:
        // command + token count + tokens)
        ASSERT_EQ(mpi->broadcastCount(), 3u);

        // Verify token data was broadcast correctly despite forward failure
        // (workers need the tokens to stay in sync)
        const auto &data = mpi->broadcasts()[2];
        EXPECT_THAT(data.int_data, ElementsAre(7, 8, 9));
    }

    TEST_F(Test__MPICoordinatedMode, PrefillExceptionStillCompletesProtocol)
    {
        // Scenario: forward() throws an exception. The protocol broadcasts
        // were already sent, so worker ranks are not left hanging.
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        mock->setThrowOnForward(true);

        bool success = runner->prefill({1, 2, 3});

        // Prefill catches the exception and returns false
        EXPECT_FALSE(success);

        // Protocol broadcasts completed before the exception
        EXPECT_EQ(mpi->broadcastCount(), 3u);
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopAbortsBeforeNextCommandAfterPrefillFailure)
    {
        // Scenario: Worker receives PREFILL, its forward() fails.
        // It must not return to the command loop: rank 0 may already be
        // blocked in a sparse collective that this worker will not enter.
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({2, 0, 0}); // token count and retired progress
        scripted->scriptInt32({10, 20}); // tokens
        // This command must remain unread after the failure.
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        mock->setForwardSuccess(false);

        // Scripted MPI has no live communicator, so the production abort edge
        // is represented as a deterministic exception.
        EXPECT_THROW(runner->runMPIWorkerLoop(), std::runtime_error);

        EXPECT_EQ(mock->forwardCallCount(), 1); // prefill called forward
        EXPECT_EQ(mock->clearCacheCount(), 0);  // no later command is allowed
        EXPECT_EQ(mpi->scriptPosition(), 3u);
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopAbortsBeforeNextCommandAfterPrefillException)
    {
        // Scenario: Worker's forward() throws during PREFILL.
        // prefill() converts it into a failure; that failure still must stop
        // this worker before it consumes a later coordinated command.
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({2, 0, 0}); // token count and retired progress
        scripted->scriptInt32({10, 20}); // tokens
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        mock->setThrowOnForward(true);

        EXPECT_THROW(runner->runMPIWorkerLoop(), std::runtime_error);

        EXPECT_EQ(mock->clearCacheCount(), 0);
        EXPECT_EQ(mpi->scriptPosition(), 3u);
    }

    TEST_F(Test__MPICoordinatedMode, WorkerLoopAbortsBeforeNextCommandAfterDecodeStepFailure)
    {
        // Scenario: Worker's forward() fails during DECODE_STEP.
        // decodeStep() returns an error result, which must terminate the real
        // MPI job rather than let the worker drift to the next command.
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
        // Prefill to set up state (1st forward call — succeeds)
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({2, 0, 0});
        scripted->scriptInt32({10, 20});
        // First decode uses prefill logits (no forward call)
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({21}); // root-published token after first decode
        // Second decode calls forward — the 2nd forward call — which we fail
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        // This command must remain unread after the failed decode.
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        // Let prefill's forward succeed, then fail on the 2nd forward (decode)
        mock->setFailAfterNForwards(1);

        EXPECT_THROW(runner->runMPIWorkerLoop(), std::runtime_error);

        // 2 forward calls total: prefill (success) + decode (failure)
        EXPECT_EQ(mock->forwardCallCount(), 2);
        EXPECT_EQ(mock->clearCacheCount(), 0);
        EXPECT_EQ(mpi->scriptPosition(), 8u);
    }

    TEST_F(Test__MPICoordinatedMode, EmptyPrefillDoesNotBroadcast)
    {
        // Scenario: Rank 0 calls prefill({}) — empty tokens.
        // This should NOT broadcast anything, because the early-exit
        // check for empty tokens happens before the broadcast code.
        // If it DID broadcast, workers would try to prefill with 0 tokens
        // and the protocol would desync.
        auto [runner, mock, mpi] = createRunner(0, 2);
        runner->setMPICoordinatedMode(true);

        bool success = runner->prefill({});

        EXPECT_FALSE(success);
        // No broadcasts should have been sent for empty tokens
        EXPECT_EQ(mpi->broadcastCount(), 0u);
    }

    TEST_F(Test__MPICoordinatedMode, MultipleRequestsCycleCorrectly)
    {
        // Simulate two complete server request cycles through the worker loop.
        // This verifies the protocol stays in sync across request boundaries.
        auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);

        // Request 1: clear → prefill → decode → decode
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({3, 0, 0}); // token count and retired progress
        scripted->scriptInt32({1, 2, 3}); // tokens
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({13}); // root-published token
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({14}); // root-published token

        // Request 2: clear → prefill → decode
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::PREFILL)});
        scripted->scriptInt32({2, 0, 0}); // token count and retired progress
        scripted->scriptInt32({4, 5}); // tokens
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::DECODE_STEP)});
        scripted->scriptInt32({0}); // decode token budget
        scripted->scriptInt32({15}); // root-published token

        // Shutdown
        scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

        auto [runner, mock, mpi] = createWorkerRunner(scripted);
        runner->runMPIWorkerLoop();

        // Request 1: prefill (1 forward) + 1st decode (uses cached logits, 0 forward) + 2nd decode (1 forward) = 2
        // Request 2: prefill (1 forward) + 1st decode (uses cached logits, 0 forward) = 1
        // Total: 3 forward calls
        EXPECT_EQ(mock->forwardCallCount(), 3);
        // Both clear_caches executed
        EXPECT_EQ(mock->clearCacheCount(), 2);
        // All script entries consumed
        EXPECT_EQ(mpi->scriptPosition(), mpi->scriptSize());
    }

    TEST_F(Test__MPICoordinatedMode, ClearCacheSkipsRedundantBackToBackCleanResetOnRootButResetsWhenDirty)
    {
        // Coordinated root: first clearCache() resets & broadcasts; immediate
        // back-to-back clearCache() skips redundant MPI/GPU reset; prefill()
        // dirties state so the next clearCache() runs cleanly again.
        {
            auto [runner, mock, mpi] = createRunner(0, 2);
            runner->setMPICoordinatedMode(true);

            runner->clearCache();
            EXPECT_EQ(mpi->broadcastCount(), 1u);
            EXPECT_EQ(mock->clearCacheCount(), 1);

            // Second consecutive clearCache() with no intervening request state
            // mutation must skip redundant broadcast and runner reset.
            runner->clearCache();
            EXPECT_EQ(mpi->broadcastCount(), 1u);
            EXPECT_EQ(mock->clearCacheCount(), 1);

            // Prefill marks state dirty -> next clearCache() must broadcast & reset.
            ASSERT_TRUE(runner->prefill({1, 2, 3}));
            mpi->clearRecords();
            runner->clearCache();
            EXPECT_EQ(mpi->broadcastCount(), 1u);
            EXPECT_EQ(mock->clearCacheCount(), 2);

            // Immediately calling clearCache() again (simulating entry clearCache
            // right after exit ~RequestCacheCleanup) is skipped cleanly.
            runner->clearCache();
            EXPECT_EQ(mpi->broadcastCount(), 1u);
            EXPECT_EQ(mock->clearCacheCount(), 2);

            // Toggling coordinated mode invalidates clean tracking.
            runner->setMPICoordinatedMode(false);
            runner->clearCache();
            EXPECT_EQ(mock->clearCacheCount(), 3);
        }

        // Non-root coordinated worker MUST NEVER skip CLEAR_CACHE received from root,
        // even when two CLEAR_CACHE commands arrive back-to-back.
        {
            auto scripted = std::make_shared<ScriptedMPIContext>(1, 2);
            scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
            scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::CLEAR_CACHE)});
            scripted->scriptInt32({static_cast<int32_t>(OrchestrationRunner::MPICommand::SHUTDOWN)});

            auto [runner, mock, mpi] = createWorkerRunner(scripted);
            runner->runMPIWorkerLoop();

            EXPECT_EQ(mock->clearCacheCount(), 2);
            EXPECT_EQ(mpi->scriptPosition(), mpi->scriptSize());
        }
    }

} // namespace
