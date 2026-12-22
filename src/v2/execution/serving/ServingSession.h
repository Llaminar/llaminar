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
 *  2. admit queued requests into free slots, restoring cached prefixes;
 *  3. decide from retained logits where allowed (forced token, unpaced or
 *     granted), committing tokens and finishing on stop/length;
 *  4. one decode forward (one token per row), then one prefill transaction
 *     with the oldest prefilling request's next chunk; a row whose prompt
 *     completes archives its prefix and decides;
 *  5. retire finished rows, freeing their slots.
 * A failed shared forward fails every resident and queued request and seals
 * the session.
 */
#pragma once

#include "execution/prefix_cache/PrefixStateSnapshot.h"
#include "execution/serving/ServingBatch.h"
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/serving/ServingContinuationManifest.h"
#include "execution/serving/ServingMTPExecutor.h"
#include "execution/mtp/MTPDepthController.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "utils/Sampler.h"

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

        /** @brief Restore a cached prompt prefix into a fresh slot; see IInferenceRunner. */
        virtual int restoreServingRowPrefix(int slot, const std::vector<int32_t> &prompt,
                                            PrefixLookupResult &admission) = 0;
        /**
         * @brief Whether this executor serves through the pooled paged-KV
         * path (R52, F2): when TRUE the session uses ONLY pooledAdmit for
         * prefix admission/restore — a pooled refusal is a precise request
         * error, NEVER a silent ring-restore fallback inside a pooled
         * session. When FALSE the ring path is used exclusively.
         */
        virtual bool pooledConfigured() const { return false; }

        /**
         * @brief POOLED slot admission (R52): when the runner serves through
         * the composed paged-KV instance the session calls this INSTEAD of
         * the ring prefix restore. The executor admits the retention record
         * (flow.admit with the resolver's single typed path) and, on a hit,
         * restores the stored prefix into the slot's pooled binding.
         * @return true = the slot is pooled (set @p restored_tokens to the
         *         restored prefix row count; the remaining prompt prefills
         *         through the pooled single row-batch); false = pooled
         *         serving is not configured on this executor and the caller
         *         keeps the ring path (no fallback: the mode is chosen once
         *         by configuration, never per request).
         */
        virtual bool pooledAdmit(int slot, std::uint64_t request_id,
                                 std::string_view retention,
                                 std::string_view key,
                                 const std::vector<int32_t> &prompt,
                                 int &restored_tokens,
                                 PooledServingObservation &observation)
        {
            (void)slot; (void)request_id; (void)retention; (void)key;
            (void)prompt;
            restored_tokens = 0;
            observation = PooledServingObservation{};
            return false;
        }
        /** @brief Publish real prefill logits, never a sampled token or decode row. */
        virtual bool publishPooledTerminal(int, std::span<const float>) { return true; }

        /** @brief Bound a prefill step so it ends where recurrent state must be saved. */
        virtual std::size_t pooledPrefillChunk(int, std::size_t, std::size_t chunk) const { return chunk; }

        /** @brief Retain the completed prompt before releasing a pooled seat. */
        virtual bool pooledDemote(int slot) { (void)slot; return true; }

        /**
         * @brief Whether a queued request that can reach @p peak_rows KV rows may start now.
         * @param reason Set when the request must wait or can never fit.
         * An executor without a pool admits every request.
         */
        virtual PooledAdmission pooledAdmission(int peak_rows, std::string &reason) = 0;
        /** @brief Record the peak KV rows of the request just admitted on @p slot. */
        virtual void pooledBindPeak(int slot, int peak_rows) = 0;
        /**
         * @brief Rows of a shared forward that may run without breaking the pool's completion plan.
         * @return Indices into @p slots in input order; an executor without a
         *         pool returns everyRow(slots.size()).
         */
        virtual std::vector<std::size_t> pooledStepPlan(const std::vector<int> &slots,
            const std::vector<std::vector<int>> &rows) = 0;
        /**
         * @brief True when the last forwardServingRows() refused before submitting anything.
         *
         * Every slot's state is then unchanged, so the session fails only one
         * request of that step instead of sealing the session.
         */
        virtual bool servingStepRefusedBeforeSubmission() const = 0;
        /** @return The indices 0..@p rows-1: every row of a step runs. */
        static std::vector<std::size_t> everyRow(std::size_t rows)
        {
            std::vector<std::size_t> all(rows);
            for (std::size_t i = 0; i < rows; ++i) all[i] = i;
            return all;
        }

        /** @brief Archive a slot's consumed prompt; see IInferenceRunner. */
        virtual bool harvestServingRowPrefix(int slot, const PrefixLookupResult &admission,
                                             const std::vector<int32_t> &prompt) = 0;

        /** @brief Diagnostic of the last failed forward (may be empty). */
        virtual std::string servingRowError() const { return {}; }

        /**
         * @brief Export the complete KV continuation of one resident slot.
         *
         * plan P4: suspension must retain the ACTUAL executor KV/auxiliary
         * referents, not host metadata. An executor that cannot export the
         * exact slot state returns empty; the session then refuses suspension
         * with a precise pre-mutation diagnostic (never resets/erases state
         * it cannot restore).
         */
        virtual std::optional<std::vector<std::byte>> exportSlotKV(int slot) const
        {
            return std::nullopt; // Unsupported: refuse suspension, never lose state.
        }

        /**
         * @brief Import an exported KV continuation into its slot.
         * @return True when the exact exported bytes were reinstalled at the
         * slot's post-reset position; false when the import is unsupported or
         * the export identity does not match (restore then refuses, never
         * fabricates continuity).
         */
        virtual bool importSlotKV(int slot, std::span<const std::byte> bytes)
        {
            (void)slot; (void)bytes;
            return false; // Unsupported: restore refuses pre-mutation.
        }

        /**
         * @brief Verify the imported slot KV length equals the advertised
         *        continuation length (H2: the session resumes from the
         *        manifest's cached_tokens; a mismatch would silently diverge
         *        the next forward).
         * @return True when the imported slot's KV length is exactly
         *         @p expected (or the executor cannot report it, which is a
         *         hard refusal — never an optimistic assumption).
         */
        virtual bool resumedSlotKVLength(int /*slot*/, int /*expected*/) const
        {
            return false; // Unsupported: restore refuses (no fabrication).
        }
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

        /**
         * @brief A RESIDENT request was suspended at a transaction boundary.
         * @param id The request whose complete continuation was captured.
         * @param slot The physical slot retired for reuse.
         * @param cached_tokens KV length at the settlement boundary.
         */
        virtual void suspended(std::uint64_t id, int slot, int cached_tokens) {}

        /**
         * @brief A suspended request was restored with its complete continuation.
         * @param id The restored request identity (original S record).
         * @param slot The physical slot the continuation now occupies.
         * @param cached_tokens KV length advertised at restore.
         */
        virtual void restored(std::uint64_t id, int slot, int cached_tokens) {}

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

    class ServingSession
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
        /** @brief Fresh per-session issue nonce (C2: manifest session binding). */
        std::uint64_t sessionNonce() const noexcept { return session_nonce_; }

        /**
         * @brief Submit one immutable request with the TYPED outcome.
         *
         * Direct when a free resident slot exists, Queued when admitted into
         * the bounded queue, Refused otherwise (invalid request, duplicate
         * live id, sealed session, queue full). @p error is populated on
         * Refused with the precise diagnostic; the caller's response
         * incarnation is only minted on Direct/Queued.
         */
        ServingSubmissionOutcome submit(ServingBatchRequest request, std::string &error);
        void cancel(std::uint64_t id);
        void grant(std::uint64_t id, int tokens);
        void force(std::uint64_t id, int32_t token);

        /** @brief One shared execution step (see file comment). */
        std::vector<ServingBatchEvent> step();

        /**
         * @brief Suspend one resident request at a transaction boundary.
         *
         * The row's complete continuation (identity, law, prompt/KV progress,
         * output credit, forced instructions, cancellation and sampler/RNG
         * history) is captured into a manifest, the slot is reset and retired
         * for reuse, and the request keeps its original S record/response
         * lease semantics (no new Q credit is consumed).
         * @return The manifest on success; empty with @p error when the id is
         * not resident, the session is inactive, or the row is mid-forward.
         */
        std::optional<ServingContinuationManifest> suspend(std::uint64_t id, std::string &error);

        /**
         * @brief Restore one suspended request into its original request state.
         * @param manifest Continuation captured by suspend() (rvalue; C2).
         * @return True when the row was restored (its next decision is the
         * exact no-movement continuation); false with @p error when the
         * manifest is incomplete, foreign, the slot is busy, or the session is
         * sealed. On ANY refusal the manifest is NOT consumed (the caller
         * keeps the continuation; no silent loss), and the request stays
         * tracked as an outstanding suspension until a defined terminal.
         */
        bool restore(ServingContinuationManifest &&manifest, std::string &error);

        bool idle() const noexcept { return rows_.empty() && queue_.empty(); }
        bool hasRunnableWork() const;
        ServingBatchOccupancy occupancy() const noexcept
        {
            return {static_cast<int>(rows_.size()), static_cast<int>(queue_.size())};
        }
        /** @brief Why the session sealed; empty while healthy. */
        const std::string &failure() const noexcept { return failure_; }

        /** @brief Close: reset resident slots and release all state. */
        void end();

        void setTraceRecorder(std::shared_ptr<IServingTraceRecorder> recorder) { recorder_ = std::move(recorder); }

        /**
         * @brief Pressure hook consulted before a queued request is promoted.
         *
         * @param request The queued request about to occupy a free slot.
         * @return True to promote, false to KEEP it queued (bounded
         * backpressure) so the step continues with the current cohort. The
         * default admits (no instance); production wiring supplies the
         * all-resource witness check (design §5.1). No request is dropped.
         */
        using PressureProbe =
            std::function<bool(const ServingBatchRequest &)>;
        void setPressureProbe(PressureProbe probe) { pressure_probe_ = std::move(probe); }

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
            int cached_prompt_tokens = 0;    ///< Prompt tokens restored from the prefix cache.
            int prefix_matched_blocks = 0;   ///< §8.3 matched logical blocks.
            bool pooled_lookup_enabled = false; ///< Independent of the ring lookup/harvest contract.
            bool pooled_hit = false;         ///< §8.3 pooled hit observation.
            bool recurrent_restored = false; ///< The hit restored recurrent state too.
            std::string pooled_source_tier;  ///< §8.3 pooled source tier ("disk"/"-").
            PrefixLookupResult prefix_admission; ///< Immutable identity for the prompt harvest.
            std::vector<int32_t> sampler_decisions; ///< Every committed decision (RNG history).
            Sampler::State sampler_state;           ///< Exact RNG/penalty/DRY state (P4).
            /// Per-request MTP state: seed authorship from admission, law and learner from the first round.
            MTPRequestState mtp;
        };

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
        /**
         * @brief One MTP round for each listed row, through the pool's step plan.
         * @param rows Indices into rows_ of requests ready to feed their last token.
         * @param depths Their mtpRoundDepth() values (positive).
         * @return False when a shared failure leaves seat state unknown (the session seals).
         */
        bool runMTPWindow(const std::vector<std::size_t> &rows, const std::vector<int> &depths,
                          MTPStepChannels &channels);

        /**
         * @brief Fail all resident and queued requests, seal, and return @p events.
         *
         * The returned vector is the NORMAL terminal channel: every resident
         * and queued request receives exactly one Error event. Callers that
         * seal from outside a step (suspension reset failure) must PUBLISH
         * this vector through pending_events_ (drained by the next step),
         * never discard it — a dropped vector leaves response owners without
         * their terminal event.
         */
        std::vector<ServingBatchEvent> sealAll(const std::string &reason, std::vector<ServingBatchEvent> events);
        /** @brief Terminal events produced outside a step (suspension seal), drained once by step(). */
        std::vector<ServingBatchEvent> pending_events_;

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
        PressureProbe pressure_probe_; ///< Optional §5.1 all-resource witness probe.
        int capacity_ = 0;
        int queue_capacity_ = 0; ///< Admitted bounded queue depth Q (design §4.1).
        bool active_ = false;
        std::uint64_t session_nonce_ = 0;       ///< Fresh per-session issue nonce (C2).
        /** @brief Terminal metadata of one outstanding suspension (C2). */
        struct OutstandingSuspension
        {
            int prompt_tokens = 0;
            int completion_tokens = 0;
        };
        /** @brief Outstanding suspended requests NOT yet restored (C2). */
        std::map<std::uint64_t, OutstandingSuspension> outstanding_suspensions_;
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
        std::shared_ptr<IServingTraceRecorder> recorder_;
    };
} // namespace llaminar2
