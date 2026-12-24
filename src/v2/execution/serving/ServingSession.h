/**
 * @file ServingSession.h
 * @brief The continuous-batching serving session owned by OrchestrationRunner.
 *
 * OrchestrationRunner is the sole lifecycle authority of serving; it owns one
 * ServingSession and delegates its serving ABI (beginServingBatch,
 * stepServingBatch, ...) to it. The session holds every request's host-owned
 * row state — slot, sampler, seed, prompt progress, grant, forced tokens,
 * cancellation, retained decision logits — and drives slot-addressed shared
 * forwards through IServingRowExecutor, the narrow seam to the inference
 * runner. That seam also lets device-free tests replay recorded executor
 * behaviour through this exact production code.
 *
 * Step order (one call to step()):
 *  1. apply cancellations (queued requests finish at once);
 *  2. continue requests that waited for cached pages, then admit queued
 *     requests into free slots, restoring cached prefixes;
 *  3. decide from retained logits where allowed (forced token, unpaced or
 *     granted), committing tokens and finishing on stop/length;
 *  4. one decode forward (one token per row), then one prefill transaction
 *     with the oldest prefilling request's next chunk; a row whose prompt
 *     completes archives its prefix and decides;
 *  5. retire finished rows, freeing their slots.
 * A failed shared forward fails every resident and queued request and seals
 * the session.
 *
 * Disk work of the prefix cache runs beside the steps. A request whose cached
 * pages are still being read, or whose next page is still being freed, skips
 * steps while the others continue. So does a request whose pages the pool has
 * moved out for an older one; everything else about it stays here. When nobody
 * can continue, the session has no runnable work until that disk work finishes.
 */
#pragma once

#include "execution/serving/IServingSession.h"
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/serving/ServingMTPExecutor.h"
#include "execution/mtp/MTPDepthController.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "utils/Sampler.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    /**
     * @brief Slot-addressed row execution the session drives (the inference runner).
     *
     * Slots are KV sequences 0..capacity-1. A forward appends each row's
     * tokens to its slot at the slot's current position and exposes, per row,
     * the logits of that row's last token.
     */
    class IServingRowExecutor
    {
    public:
        virtual ~IServingRowExecutor() = default;

        /** @brief One shared forward; row r appends rows[r] to slot slots[r]. */
        virtual bool forwardServingRows(const std::vector<int> &slots,
                                        const std::vector<std::vector<int>> &rows) = 0;

        /**
         * @brief Let the next forward replace the embeddings of placeholder tokens (images).
         * @param rows Rows of the request whose prompt chunk comes next, or null to replace nothing.
         * @return False when they do not fit; nothing is replaced then.
         */
        virtual bool stagePromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) = 0;

        /** @brief Logits (vocab floats) of row @p row's last token after the last forward. */
        virtual const float *servingRowLogits(int row) const = 0;

        /**
         * @brief MTP rounds of this executor's seats, or null when it serves without MTP.
         *
         * When present, every request decodes in speculative rounds (propose,
         * verify, decide each row as serial decode would, settle) instead of
         * one token per step.
         */
        virtual const ServingMTPBinding *servingMTP() const = 0;

        /** @brief Empty slot @p slot (sequence retirement). */
        virtual bool resetServingRow(int slot) = 0;

        /** @brief The seats of the KV pool, one per slot. They decide about admission,
         * prefixes and the rows of a step. */
        virtual IPooledServingSeats &seats() const = 0;
        /**
         * @brief True when the last forwardServingRows() refused before submitting anything.
         *
         * Every slot's state is then unchanged, so the session fails only one
         * request of that step instead of sealing the session.
         */
        virtual bool servingStepRefusedBeforeSubmission() const = 0;
        /** @brief Diagnostic of the last failed forward (may be empty). */
        virtual std::string servingRowError() const { return {}; }
    };

    /**
     * @brief Diagnostic observer of a session (trace recording for replay).
     *
     * Called synchronously on the session's owning thread; it must not call
     * back into the session.
     */
    class IServingTraceRecorder
    {
    public:
        virtual ~IServingTraceRecorder() = default;

        /** @brief A request entered slot @p slot with its resolved (nonzero) seed. */
        virtual void admitted(const ServingBatchRequest &request, int slot, int restored_prompt_tokens) = 0;

        /** @brief Observe the restored first decision without fabricating a forward. */
        virtual void restoredTerminal(int, std::span<const float>) {}

        /** @brief A shared forward returned these per-row logits (vocab floats each). */
        virtual void forwarded(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows,
                               const std::vector<const float *> &row_logits, int vocab) = 0;

        /** @brief The events of one completed step. */
        virtual void stepped(const std::vector<ServingBatchEvent> &events) = 0;
    };

    /** @brief Production sampler of a decision (serial/MTP output-position contract). */
    int sampleServingDecision(Sampler &sampler, const float *logits, std::size_t vocab_size,
                              const SamplingParams &params, int logical_position);

    class ServingSession final : public IServingSession
    {
    public:
        /** @brief How a request's verifier decides its rows (fixed when the request starts MTP). */
        enum class MTPLaw : std::uint8_t
        {
            Greedy,           ///< Temperature zero: argmax drafts, accept while equal to the serial argmax.
            SerialEquivalent, ///< Authored seed: every token is the serial keyed sample; a draft is accepted when equal.
            Rejection,        ///< Unauthored seed: probability-ratio acceptance with residual correction.
        };
        /** @brief Per-request MTP state: whether the seed was authored, its law and its own depth learner. */
        struct MTPRequestState
        {
            /// The client authored the seed (recorded at admission, before a zero seed is resolved).
            bool seed_authored = false;
            MTPLaw law = MTPLaw::Greedy;
            /// Engaged on the request's first MTP round.
            std::optional<MTPDepthController> learner;
            /// Counters of its rounds so far; mtpReport() adds what the learner knows.
            ServingMTPReport rounds;
        };
        /** @brief Max prompt tokens one entering request adds per shared step. */
        // R55d (review-sealed geometry): the per-request prefill compute chunk
        // is a TYPED CONFIGURABLE token count (default 64 = page 8 * 8), not a
        // kernel constant; the resolved value comes from the canonical config.
        static constexpr int kPrefillChunk = 64;
        int chunk_tokens_ = kPrefillChunk;

        /**
         * @param rows Row executor; must outlive the session.
         * @param context Admitted context (tokens per slot).
         * @param vocab Logits per decision.
         */
        ServingSession(IServingRowExecutor &rows, int context, int vocab,
                       int chunk_tokens = kPrefillChunk);
        int chunkTokens() const noexcept { return chunk_tokens_; }

        /**
         * @brief Open with @p capacity resident slots (all reset).
         * @param slots_to_reset Slots owned by the executor (>= capacity).
         * @param queue_capacity Admitted bounded queue depth Q (design §4.1,
         * exact-or-reject: requests beyond it are Refused, never silently
         * accepted). Zero = any queued request is Refused (Q=0).
         */
        bool begin(int capacity, int slots_to_reset, std::string &error,
                   std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage = nullptr,
                   int queue_capacity = 0);
        bool active() const noexcept { return active_; }

        /**
         * @brief Submit one immutable request with the TYPED outcome.
         *
         * Direct when a free resident slot exists, Queued when admitted into
         * the bounded queue, Refused otherwise (invalid request, duplicate
         * live id, sealed session, queue full). @p error is populated on
         * Refused with the precise diagnostic; the caller's response
         * incarnation is only minted on Direct/Queued.
         */
        ServingSubmissionOutcome submit(ServingBatchRequest request, std::string &error) override;
        void cancel(std::uint64_t id) override;
        void grant(std::uint64_t id, int tokens) override;
        void force(std::uint64_t id, int32_t token) override;

        /** @brief One shared execution step (see file comment). */
        std::vector<ServingBatchEvent> step() override;

        bool idle() const noexcept override { return rows_.empty() && queue_.empty(); }
        /**
         * @brief Whether the next step can make progress.
         *
         * False while every request waits for a grant, for another request or
         * for disk work. A command or finished disk work changes that.
         */
        bool hasRunnableWork() const override;
        ServingBatchOccupancy occupancy() const override
        {
            const auto suspensions = executor_.seats().suspensions();
            return {static_cast<int>(rows_.size()), static_cast<int>(queue_.size()), suspensions.now, suspensions.total};
        }
        /** @brief Why the session sealed; empty while healthy. */
        const std::string &failure() const noexcept override { return failure_; }

        /** @brief Close: reset resident slots and release all state. */
        void end() override;

        void setTraceRecorder(std::shared_ptr<IServingTraceRecorder> recorder) override { recorder_ = std::move(recorder); }

    private:
        /**
         * @brief One resident request; owns slot `slot` for its lifetime, its
         *        sampler/history and position-keyed RNG, so its tokens do not
         *        depend on which requests share a step. Logits after a forward
         *        are retained until the request may decide (unpaced, granted or
         *        forced): deferring a position-keyed decision does not change it.
         */
        struct Row
        {
            ServingBatchRequest request;
            int slot = -1;
            std::chrono::steady_clock::time_point started_at;
            std::optional<std::chrono::steady_clock::time_point> prompt_ready_at;
            Sampler sampler;
            std::size_t prompt_consumed = 0; ///< Prompt tokens already in KV.
            int cached_tokens = 0;           ///< KV length of this slot.
            int completion_tokens = 0;
            int32_t last_token = 0;          ///< Last committed token.
            bool needs_feed = false;         ///< last_token is not yet in KV.
            bool has_logits = false;         ///< The slot's decision row holds the next decision.
            int grant = 0;                   ///< Paced tokens still allowed.
            std::deque<int32_t> forced;      ///< Tokens to commit instead of sampling.
            bool cancelled = false;
            bool loading = false;            ///< The seat still waits for its cached prefix.
            bool held = false;               ///< The pool left this row out of the last step.
            std::string failure;             ///< Why the row ends at the next retirement; empty while healthy.
            int cached_prompt_tokens = 0;    ///< Prompt tokens restored from the prefix cache.
            int prefix_matched_blocks = 0;   ///< Matched cache pages.
            bool pooled_lookup_enabled = false; ///< Independent of the ring lookup/harvest contract.
            bool pooled_hit = false;         ///< The prefix came from the pool.
            bool recurrent_restored = false; ///< The hit restored recurrent state too.
            std::string pooled_source_tier;  ///< "ram", "disk" or "-".
            /// Per-request MTP state: seed authorship from admission, law and learner from the first round.
            MTPRequestState mtp;
        };

        /**
         * @brief Record what a ready seat restored, so that the row can continue from there.
         * @return False when the reported prefix contradicts itself.
         */
        bool adoptPrefix(Row &row, const PooledServingObservation &seen);
        /** @brief Let the pool choose which rows of a step run now, and mark the others as held. */
        std::vector<std::size_t> planRows(const std::vector<std::size_t> &rows,
                                          const std::vector<std::vector<int>> &tokens);

        /** @brief Step-local channels the MTP window writes (ServingMTPWindow.cpp). */
        struct MTPStepChannels
        {
            std::vector<ServingFinishReason> &finish;
            std::vector<std::string> &finish_error;
            std::function<ServingBatchEvent &(const Row &)> event_of;
        };
        /**
         * @brief Draft depth of the request's next round, or zero for one plain decode row.
         *
         * Zero without an MTP binding, with a forced token pending, or when
         * the output budget, the context or the pacing grant leaves room for
         * one decision only. Lazily creates the request's MTP state.
         */
        int mtpRoundDepth(Row &row);
        /** @return What the request's rounds did, or empty when the server runs no MTP. */
        std::optional<ServingMTPReport> mtpReport(const Row &row) const;
        /**
         * @brief One MTP round for each listed row, through the pool's step plan.
         * @param rows Indices into rows_ of requests ready to feed their last token.
         * @param depths Their mtpRoundDepth() values (positive).
         * @return False when a shared failure leaves seat state unknown (the session seals).
         */
        bool runMTPWindow(const std::vector<std::size_t> &rows, const std::vector<int> &depths,
                          MTPStepChannels &channels);
        /** @brief What a request decided on its verifier rows. */
        struct RoundDecision
        {
            int published = 0; ///< Rows whose token is history: the fed one and the accepted drafts.
            int decided = 0;   ///< Rows that gave a token.
        };
        /**
         * @brief Decide the verifier rows of one request in order, as serial decode would.
         * @param base KV length before the fed token.
         * @param distributions What each draft was drawn from; only for the rejection law.
         * @param logits_of Logits of one verifier row.
         * @return Empty when a row has no usable logits.
         */
        std::optional<RoundDecision> decideMTPRound(std::size_t r, int base, const std::vector<int32_t> &drafts,
            const std::vector<std::vector<SamplingDistributionEntry>> &distributions, MTPStepChannels &channels,
            const std::function<const float *(int)> &logits_of);
        /** @brief Count a settled round of @p depth drafts and tell the depth learner. */
        void recordMTPRound(std::size_t r, int planned, int depth, const RoundDecision &round, const MTPStepChannels &channels);

        /**
         * @brief Fail all resident and queued requests, seal, and return @p events.
         *
         * Every one of them gets exactly one Error event.
         */
        std::vector<ServingBatchEvent> sealAll(const std::string &reason, std::vector<ServingBatchEvent> events);
        float *decisionLogits(int slot)
        {
            return decision_logits_.data() + static_cast<std::size_t>(slot) * static_cast<std::size_t>(vocab_);
        }

        /** @return Whether @p row may decide its next token now: a forced token, unpaced, or a live grant. */
        static bool mayDecide(const Row &row) noexcept
        {
            return !row.forced.empty() || !row.request.paced || row.grant > 0;
        }

        /**
         * @brief The serial decision of one row from one row of logits.
         *
         * The single decision contract every path uses: a forced token wins;
         * otherwise the row's sampler draws (consuming one grant when paced).
         * A sampled stop token is returned and counted but never fed back; any
         * other token becomes the row's next input. Length ends the request at
         * its output budget or one row before the context. The caller decides
         * only when mayDecide(row) holds.
         * @param logits Vocabulary logits of the row's current position.
         * @param event The row's event of this step; tokens and digests append.
         * @param law_token A token the request's MTP rejection law decided from
         *        these logits; it takes the place of the serial draw (with the
         *        same grant, stop and length effects). A forced token still wins.
         * @return Stop or Length when this decision ends the request, otherwise None.
         */
        ServingFinishReason decideRow(Row &row, const float *logits, ServingBatchEvent &event,
                                      std::optional<int32_t> law_token);

        IServingRowExecutor &executor_;
        const int context_;
        const int vocab_;
        int capacity_ = 0;
        int queue_capacity_ = 0; ///< Admitted bounded queue depth Q (design §4.1).
        bool active_ = false;
        std::vector<Row> rows_;                 ///< Resident requests (any order).
        std::vector<bool> slot_busy_;
        std::deque<ServingBatchRequest> queue_; ///< Waiting for a free slot (FIFO).
        std::vector<std::uint64_t> cancellations_;
        std::map<std::uint64_t, int> pending_grants_;                 ///< Received while queued.
        std::map<std::uint64_t, std::vector<int32_t>> pending_forced_; ///< Received while queued.
        /**
         * @brief One retained decision-logits row per resident slot (capacity x
         *        vocab FP32), allocated when the session opens and priced by
         *        the serving pool's ServingSlotDecisionGeometry.
         */
        std::vector<float> decision_logits_;
        /// PMA claim backing decision_logits_ (released after the store is freed).
        std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage_;
        std::string failure_;
        bool stalled_ = false; ///< The last step changed nothing, and no command arrived since.
        std::shared_ptr<IServingTraceRecorder> recorder_;
    };
} // namespace llaminar2
