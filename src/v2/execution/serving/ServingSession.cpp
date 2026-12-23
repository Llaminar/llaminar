/**
 * @file ServingSession.cpp
 * @brief Continuous-batching session step logic (see ServingSession.h).
 */

#include "execution/serving/ServingSession.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <random>

namespace llaminar2
{
    ServingSession::ServingSession(IServingRowExecutor &rows, int context, int vocab,
                                   int chunk_tokens)
        : executor_(rows), context_(context), vocab_(vocab), chunk_tokens_(chunk_tokens)
    {
    }

    bool ServingSession::begin(int capacity, int slots_to_reset, std::string &error,
                               std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage,
                               int queue_capacity)
    {
        if (active_)
        {
            error = "Serving batch session is already open";
            return false;
        }
        if (capacity <= 0 || slots_to_reset < capacity || vocab_ <= 0 || context_ <= 0 ||
            queue_capacity < 0)
        {
            error = "Serving batch capacity, vocabulary, context or queue bound is invalid";
            return false;
        }
        for (int slot = 0; slot < slots_to_reset; ++slot)
            if (!executor_.resetServingRow(slot))
            {
                error = "Serving batch could not reset slot " + std::to_string(slot);
                return false;
            }
        const std::size_t decision_floats = static_cast<std::size_t>(capacity) * static_cast<std::size_t>(vocab_);
        if (decision_storage &&
            (!decision_storage->valid() || decision_storage->bytes() < decision_floats * sizeof(float)))
        {
            error = "Serving decision storage claim does not cover " + std::to_string(decision_floats * sizeof(float)) +
                    " bytes";
            return false;
        }
        rows_.clear();
        rows_.reserve(static_cast<std::size_t>(capacity));
        slot_busy_.assign(static_cast<std::size_t>(capacity), false);
        // The claim is held for the store's whole lifetime (released in end()).
        decision_storage_ = std::move(decision_storage);
        decision_logits_.assign(decision_floats, 0.0f);
        queue_.clear();
        cancellations_.clear();
        pending_grants_.clear();
        pending_forced_.clear();
        failure_.clear();
        capacity_ = capacity;
        queue_capacity_ = queue_capacity;
        active_ = true;
        return true;
    }

    ServingSubmissionOutcome ServingSession::submit(ServingBatchRequest request, std::string &error)
    {
        if (!active_)
        {
            error = "Serving batch session is not open";
            return ServingSubmissionOutcome::Refused;
        }
        if (request.prompt.empty() || request.max_new_tokens <= 0)
        {
            error = "Serving request requires a prompt and a positive output budget";
            return ServingSubmissionOutcome::Refused;
        }
        if (static_cast<int>(request.prompt.size()) >= context_)
        {
            error = "Serving request prompt exceeds the admitted context";
            return ServingSubmissionOutcome::Refused;
        }
        if (!failure_.empty())
        {
            error = "Serving session failed: " + failure_;
            return ServingSubmissionOutcome::Refused;
        }
        if (std::any_of(rows_.begin(), rows_.end(), [&](const Row &row) {
                return row.request.id == request.id;
            }) || std::any_of(queue_.begin(), queue_.end(), [&](const ServingBatchRequest &queued) {
                return queued.id == request.id;
            }))
        {
            error = "Serving request id is already live: " + std::to_string(request.id);
            return ServingSubmissionOutcome::Refused;
        }
        // Bounded queue Q (design §4.1, exact-or-reject): beyond the admitted
        // depth the request is REFUSED, never silently accepted. The outcome
        // reports Direct when a resident slot is free at THIS instant (the
        // request is promoted at the next step start without gaining a queued
        // position), Queued otherwise. Both accepted paths use the SAME
        // queue/slot promotion machinery — no parallel Row construction here.
        // Exact class accounting (design §4.1): a request is Direct when the
        // resident slots are not fully claimed (rows_ + queue_ < capacity,
        // because a Direct request is promoted at the next step without a
        // queued position). Otherwise it consumes one of the admitted Q queue
        // positions; a full Q refuses typed.
        const std::size_t live = rows_.size() + queue_.size();
        if (live < static_cast<std::size_t>(capacity_))
        {
            stalled_ = false;
            queue_.push_back(std::move(request));
            return ServingSubmissionOutcome::Direct;
        }
        // Requests promoted into free slots at the next step start do not
        // hold a queue position; only those beyond the free slots wait.
        const std::size_t free_slots = rows_.size() < static_cast<std::size_t>(capacity_)
            ? static_cast<std::size_t>(capacity_) - rows_.size() : 0;
        const std::size_t waiting = queue_.size() > free_slots ? queue_.size() - free_slots : 0;
        if (waiting >= static_cast<std::size_t>(queue_capacity_))
        {
            error = "Serving queue is full (admitted Q=" +
                std::to_string(queue_capacity_) + ")";
            return ServingSubmissionOutcome::Refused;
        }
        stalled_ = false;
        queue_.push_back(std::move(request));
        return ServingSubmissionOutcome::Queued;
    }

    ServingFinishReason ServingSession::decideRow(Row &row, const float *logits, ServingBatchEvent &event,
                                                  std::optional<int32_t> law_token)
    {
        if (row.request.record_logit_digests)
        {
            // Byte-exact identity of the decision's inputs: any change of
            // arithmetic by batch composition changes the digest.
            std::uint64_t digest = 1469598103934665603ull;
            const auto *bytes = reinterpret_cast<const unsigned char *>(logits);
            for (std::size_t i = 0; i < static_cast<std::size_t>(vocab_) * sizeof(float); ++i)
                digest = (digest ^ bytes[i]) * 1099511628211ull;
            event.logit_digests.push_back(digest);
        }
        int32_t token = 0;
        bool sampled = false;
        if (!row.forced.empty())
        {
            token = row.forced.front();
            row.forced.pop_front();
        }
        else
        {
            token = law_token ? *law_token
                              : static_cast<int32_t>(sampleServingDecision(row.sampler, logits,
                                    static_cast<std::size_t>(vocab_), row.request.sampling, row.cached_tokens));
            sampled = true;
            if (row.request.paced)
                --row.grant;
        }
        row.has_logits = false;
        if (sampled && std::find(row.request.stop_tokens.begin(), row.request.stop_tokens.end(), token) !=
                           row.request.stop_tokens.end())
        {
            // Like the scalar decodeStep(), the terminal stop token is
            // returned (and counted) so consumers can tell a model EOS
            // from a length boundary; it is never fed back.
            ++row.completion_tokens;
            event.tokens.push_back(token);
            event.completion_tokens = row.completion_tokens;
            return ServingFinishReason::Stop;
        }
        row.sampler.record_token(token);
        row.last_token = token;
        row.needs_feed = true;
        ++row.completion_tokens;
        event.tokens.push_back(token);
        event.completion_tokens = row.completion_tokens;
        if (row.completion_tokens >= row.request.max_new_tokens || row.cached_tokens + 1 >= context_)
            return ServingFinishReason::Length;
        return ServingFinishReason::None;
    }

    void ServingSession::cancel(std::uint64_t id) { cancellations_.push_back(id); }

    void ServingSession::grant(std::uint64_t id, int tokens)
    {
        if (tokens <= 0)
            return;
        for (auto &row : rows_)
            if (row.request.id == id)
            {
                row.grant += tokens;
                return;
            }
        for (const auto &queued : queue_)
            if (queued.id == id)
            {
                // Admission carries the grant: a queued request has no row yet.
                pending_grants_[id] += tokens;
                return;
            }
    }

    void ServingSession::force(std::uint64_t id, int32_t token)
    {
        for (auto &row : rows_)
            if (row.request.id == id)
            {
                row.forced.push_back(token);
                return;
            }
        // Unknown or finished ids are ignored (like grants); only a queued
        // request carries forced tokens into admission.
        for (const auto &queued : queue_)
            if (queued.id == id)
            {
                pending_forced_[id].push_back(token);
                return;
            }
    }

    bool ServingSession::hasRunnableWork() const
    {
        if (!active_)
            return false;
        if (!cancellations_.empty())
            return true;
        if (const auto *pool = executor_.pooledSeats(); pool && pool->ready())
            return true;
        // A queued, loading or held request waits for something. Trying again
        // helps only after the last step or a command has changed something.
        if (!stalled_ && !queue_.empty() &&
            std::find(slot_busy_.begin(), slot_busy_.end(), false) != slot_busy_.end())
            return true;
        for (const auto &row : rows_)
        {
            if (row.cancelled || !row.failure.empty())
                return true;
            if (row.loading || row.held)
            {
                if (!stalled_)
                    return true;
                continue;
            }
            if (row.prompt_consumed < row.request.prompt.size() ||
                ((row.has_logits || row.needs_feed) && mayDecide(row)))
                return true;
        }
        return false;
    }

    bool ServingSession::adoptPrefix(Row &row, const PooledServingObservation &seen)
    {
        // A complete hit needs no forward only when this exact prompt also
        // supplied the full unsampled logits of its last token.
        const auto prompt = static_cast<int>(row.request.prompt.size());
        const bool complete = !seen.terminal_logits.empty();
        if (seen.restored_rows < 0 || seen.restored_rows > prompt || (seen.restored_rows == prompt) != complete ||
            (complete && (!seen.hit || seen.terminal_logits.size() != static_cast<std::size_t>(vocab_))))
            return false;
        if (complete)
            std::copy(seen.terminal_logits.begin(), seen.terminal_logits.end(), decisionLogits(row.slot));
        row.loading = false;
        row.has_logits = complete;
        row.cached_tokens = row.cached_prompt_tokens = seen.restored_rows;
        row.prompt_consumed = static_cast<std::size_t>(seen.restored_rows);
        row.prefix_matched_blocks = seen.matched_blocks;
        row.pooled_lookup_enabled = seen.lookup_enabled;
        row.pooled_hit = seen.hit;
        row.recurrent_restored = seen.recurrent_restored;
        row.pooled_source_tier = seen.source_tier;
        if (recorder_)
        {
            recorder_->admitted(row.request, row.slot, seen.restored_rows);
            if (complete)
                recorder_->restoredTerminal(row.slot, seen.terminal_logits);
        }
        return true;
    }

    std::vector<std::size_t> ServingSession::planRows(const std::vector<std::size_t> &rows,
                                                      const std::vector<std::vector<int>> &tokens)
    {
        std::vector<std::size_t> run(rows.size());
        for (std::size_t i = 0; i < run.size(); ++i)
            run[i] = i;
        auto *pool = executor_.pooledSeats();
        if (!pool || rows.empty())
            return run;
        std::vector<int> slots;
        for (const std::size_t r : rows)
        {
            slots.push_back(rows_[r].slot);
            rows_[r].held = true;
        }
        run = pool->planStep(slots, tokens);
        for (const std::size_t index : run)
            rows_[rows.at(index)].held = false;
        return run;
    }

    void ServingSession::end()
    {
        // Closing retires every slot; the next begin() resets all slots again
        // and fails if any reset fails, so no stale state can be admitted.
        for (const auto &row : rows_)
            (void)executor_.resetServingRow(row.slot);
        rows_.clear();
        slot_busy_.clear();
        queue_.clear();
        cancellations_.clear();
        pending_grants_.clear();
        pending_forced_.clear();
        active_ = false;
        capacity_ = 0;
        failure_.clear();
        decision_logits_.clear();
        decision_logits_.shrink_to_fit();
        decision_storage_.reset(); // after the store is freed
    }

    std::vector<ServingBatchEvent> ServingSession::sealAll(const std::string &reason,
                                                           std::vector<ServingBatchEvent> events)
    {
        // Fail every resident and queued request exactly once, reset what can
        // be reset, and admit nothing more.
        failure_ = reason;
        PerfStatsCollector::addCounter("serving", "seals", 1.0, "serving_rows", "cpu");
        PerfStatsCollector::addCounter("serving", "sealed_rows", static_cast<double>(rows_.size() + queue_.size()),
                                       "serving_rows", "cpu");
        auto fail = [&](std::uint64_t id, int prompt_tokens, int completion_tokens) {
            ServingBatchEvent event;
            event.id = id;
            event.finish = ServingFinishReason::Error;
            event.error = failure_;
            event.prompt_tokens = prompt_tokens;
            event.completion_tokens = completion_tokens;
            events.push_back(std::move(event));
        };
        for (const auto &row : rows_)
        {
            fail(row.request.id, static_cast<int>(row.request.prompt.size()), row.completion_tokens);
            (void)executor_.resetServingRow(row.slot);
        }
        for (const auto &queued : queue_)
            fail(queued.id, static_cast<int>(queued.prompt.size()), 0);
        rows_.clear();
        queue_.clear();
        pending_grants_.clear();
        pending_forced_.clear();
        std::fill(slot_busy_.begin(), slot_busy_.end(), false);
        if (recorder_)
            recorder_->stepped(events);
        return events;
    }

    std::vector<ServingBatchEvent> ServingSession::step()
    {
        std::vector<ServingBatchEvent> events;
        if (!active_)
            return events;
        auto *pool = executor_.pooledSeats();
        if (pool)
        {
            // The serving loop sleeps while only the disk works. A caller that
            // steps until the session is idle waits for it here.
            if (!hasRunnableWork() && pool->busy())
                pool->wait();
            pool->poll();
        }
        // Whether this step changes anything. If not, waiting requests are not
        // worth another try until a command arrives or disk work finishes.
        bool progressed = false;
        PerfStatsCollector::addCounter("serving", "steps", 1.0, "serving_rows", "cpu");

        // Per-request output of this step, merged into one event per request.
        std::map<std::uint64_t, ServingBatchEvent> step_events;
        auto event_of = [&](const Row &row) -> ServingBatchEvent & {
            auto &event = step_events[row.request.id];
            event.id = row.request.id;
            event.prompt_tokens = static_cast<int>(row.request.prompt.size());
            event.cached_prompt_tokens = row.cached_prompt_tokens;
            // Pooled seats never consult the ring admission. Count both a
            // lookup miss and a restored prefix, but not a disabled pool.
            event.prefix_cache_enabled = row.pooled_lookup_enabled ||
                (row.prefix_admission.cache_enabled && row.prefix_admission.supported);
            event.prefix_matched_blocks = row.prefix_matched_blocks > 0
                ? row.prefix_matched_blocks
                : (row.cached_prompt_tokens > 0 && row.prefix_admission.block_size > 0
                    ? (row.cached_prompt_tokens + row.prefix_admission.block_size - 1) / row.prefix_admission.block_size
                    : 0);
            event.pooled_hit = row.pooled_hit;
            event.recurrent_restored = row.recurrent_restored;
            event.pooled_source_tier = row.pooled_source_tier;
            event.completion_tokens = row.completion_tokens;
            return event;
        };
        auto publish = [&]() {
            for (auto &[id, event] : step_events)
                events.push_back(std::move(event));
            if (recorder_)
                recorder_->stepped(events);
            return events;
        };

        // 1. Cancellation of a queued request completes without a slot; a
        //    resident request retires at this step's retirement boundary.
        for (const std::uint64_t id : cancellations_)
        {
            for (auto it = queue_.begin(); it != queue_.end(); ++it)
                if (it->id == id)
                {
                    ServingBatchEvent event;
                    event.id = id;
                    event.finish = ServingFinishReason::Cancelled;
                    event.prompt_tokens = static_cast<int>(it->prompt.size());
                    events.push_back(std::move(event));
                    queue_.erase(it);
                    pending_grants_.erase(id);
                    pending_forced_.erase(id);
                    break;
                }
            for (auto &row : rows_)
                if (row.request.id == id)
                    row.cancelled = true;
        }
        cancellations_.clear();

        // 2. A request whose cached prefix was on disk continues once it is
        //    back in RAM. It keeps its slot and its arrival order meanwhile.
        for (auto &row : rows_)
        {
            row.held = false;
            if (pool && row.failure.empty())
                row.failure = pool->failure(row.slot);
            if (!row.loading || row.cancelled)
                continue;
            PooledServingObservation seen;
            std::string refusal;
            const auto state = pool->resume(row.slot, seen, refusal);
            if (state == PooledSeatState::Waiting)
                continue;
            progressed = true;
            row.loading = false;
            if (state == PooledSeatState::Refused)
                row.failure = "cached prefix unavailable: " + refusal;
            else if (!adoptPrefix(row, seen))
                return sealAll("Pooled terminal logits mismatch at prompt admission", events);
        }

        //    Admission: new requests take free slots while resident requests
        //    keep decoding. Each owns an immutable resolved seed
        //    (position-keyed draws), so batching never changes its stream.
        for (int slot = 0; slot < capacity_ && !queue_.empty(); ++slot)
        {
            if (slot_busy_[static_cast<std::size_t>(slot)])
                continue;
            // The KV rows the head request can reach: its prompt plus its
            // output budget, bounded by the context.
            const int head_peak = static_cast<int>(std::min<std::size_t>(
                static_cast<std::size_t>(context_),
                queue_.front().prompt.size() +
                    static_cast<std::size_t>(std::max(0, queue_.front().max_new_tokens))));
            if (pool)
            {
                // A second cold copy cannot attach a producer that has not
                // finished prefill. Keep it in FIFO (including its grants)
                // until the producer publishes or retires; do not spend a
                // second seat computing the same missing chunks. A cancelled
                // producer releases its record at the end of this step.
                const auto &head = queue_.front();
                bool waiting_for_prefix = false;
                for (const auto &peer : rows_)
                {
                    if (!peer.pooled_lookup_enabled ||
                        peer.request.prompt != head.prompt)
                        continue;
                    waiting_for_prefix = peer.prompt_consumed < peer.request.prompt.size();
                    if (!waiting_for_prefix) break; // One complete producer is enough.
                }
                if (waiting_for_prefix) break;

                // Pool completion plan: the head starts only when every
                // running request plus it can still finish in some order.
                // FIFO: a head that must wait blocks every later request.
                std::string reason;
                const auto verdict = pool->admissionVerdict(static_cast<int>(head.prompt.size()), head_peak, reason);
                // Disk work of a request that has ended can still hold frames.
                const bool running = pool->busy() || std::any_of(rows_.begin(), rows_.end(),
                    [](const Row &row) { return !row.cancelled; });
                if (verdict == PooledAdmission::Wait && running)
                {
                    PerfStatsCollector::addCounter("serving", "pool_admission_waits", 1.0,
                        "serving_rows", "cpu");
                    break;
                }
                if (verdict != PooledAdmission::Admit)
                {
                    // Nothing running can release frames for it (or it can
                    // never fit): refuse the head precisely instead of
                    // waiting forever.
                    ServingBatchEvent event;
                    event.id = queue_.front().id;
                    event.finish = ServingFinishReason::Error;
                    event.error = "pooled KV admission refused: " + reason;
                    event.prompt_tokens = static_cast<int>(queue_.front().prompt.size());
                    events.push_back(std::move(event));
                    queue_.pop_front();
                    progressed = true;
                    PerfStatsCollector::addCounter("serving", "pool_admission_refusals", 1.0,
                        "serving_rows", "cpu");
                    --slot; // the slot is still free for the next queued request
                    continue;
                }
            }
            progressed = true;
            Row row;
            row.request = std::move(queue_.front());
            queue_.pop_front();
            row.slot = slot;
            row.mtp.seed_authored = row.request.sampling.seed != 0; // MTP law: before seed resolution.
            if (row.request.sampling.seed == 0)
            {
                std::random_device entropy;
                unsigned int seed = 0;
                while (seed == 0)
                    seed = entropy();
                row.request.sampling.seed = seed;
            }
            row.sampler = Sampler(row.request.sampling.seed);
            if (row.request.sampling.repetition_penalty != 1.0f)
                for (const int32_t token : row.request.prompt)
                    row.sampler.record_prompt_token(token);
            if (auto g = pending_grants_.find(row.request.id); g != pending_grants_.end())
            {
                row.grant = g->second;
                pending_grants_.erase(g);
            }
            if (auto f = pending_forced_.find(row.request.id); f != pending_forced_.end())
            {
                row.forced.assign(f->second.begin(), f->second.end());
                pending_forced_.erase(f);
            }
            if (pool)
            {
                // The pool owns the prefix: it attaches what is in RAM now, or
                // reads it from disk while the other requests keep running.
                PooledServingObservation seen;
                std::string refusal;
                const auto state = pool->open({.slot = slot, .request_id = row.request.id,
                    .retention = row.request.prompt_cache_retention, .prompt = row.request.prompt,
                    .peak_rows = head_peak}, seen, refusal);
                if (state == PooledSeatState::Refused)
                {
                    ServingBatchEvent event;
                    event.id = row.request.id;
                    event.finish = ServingFinishReason::Error;
                    event.error = refusal.empty() ? "pooled prefix admission refused" : refusal;
                    event.prompt_tokens = static_cast<int>(row.request.prompt.size());
                    events.push_back(std::move(event));
                    if (!executor_.resetServingRow(slot))
                        return sealAll("Serving slot " + std::to_string(slot) +
                                       " could not be reset after a pooled admission refusal", events);
                    --slot; // the slot is still free for the next queued request
                    continue;
                }
                row.loading = state == PooledSeatState::Waiting;
                if (!row.loading && !adoptPrefix(row, seen))
                {
                    // Admission opened the seat but has not registered this row.
                    // Include it in the same failure/reset sweep as its peers.
                    rows_.push_back(std::move(row));
                    return sealAll("Pooled terminal logits mismatch at prompt admission", events);
                }
            }
            else
            {
                const int restored = executor_.restoreServingRowPrefix(slot, row.request.prompt, row.prefix_admission);
                if (restored < 0)
                {
                    ServingBatchEvent event;
                    event.id = row.request.id;
                    event.finish = ServingFinishReason::Error;
                    event.error = "Serving prefix restore failed";
                    event.prompt_tokens = static_cast<int>(row.request.prompt.size());
                    events.push_back(std::move(event));
                    if (!executor_.resetServingRow(slot))
                        return sealAll("Serving slot " + std::to_string(slot) +
                                       " could not be reset after a failed prefix restore", events);
                    --slot; // the slot is still free for the next queued request
                    continue;
                }
                row.cached_tokens = row.cached_prompt_tokens = restored;
                // A complete ring hit still computes its last token.
                row.prompt_consumed = static_cast<std::size_t>(
                    restored > 0 && restored == static_cast<int>(row.request.prompt.size()) ? restored - 1 : restored);
                row.prefix_matched_blocks = restored > 0 && row.prefix_admission.block_size > 0
                    ? 1 + (restored - 1) / row.prefix_admission.block_size : 0;
                if (recorder_)
                    recorder_->admitted(row.request, slot, restored);
            }
            PerfStatsCollector::addCounter("serving", "row_admissions", 1.0, "serving_rows", "cpu");
            slot_busy_[static_cast<std::size_t>(slot)] = true;
            rows_.push_back(std::move(row));
        }

        std::vector<ServingFinishReason> finish(rows_.size(), ServingFinishReason::None);
        std::vector<std::string> finish_error(rows_.size());
        for (std::size_t r = 0; r < rows_.size(); ++r)
            if (rows_[r].cancelled)
                finish[r] = ServingFinishReason::Cancelled;
            else if (!rows_[r].failure.empty())
            {
                finish[r] = ServingFinishReason::Error;
                finish_error[r] = rows_[r].failure;
            }

        // 3. Decide the next token from retained logits when allowed: a forced
        //    token wins; otherwise sample when unpaced or granted.
        const auto may_decide = [](const Row &row) { return mayDecide(row); };
        auto decide = [&](std::size_t r) {
            Row &row = rows_[r];
            const auto ended = decideRow(row, decisionLogits(row.slot), event_of(row), std::nullopt);
            if (ended != ServingFinishReason::None)
                finish[r] = ended;
        };
        for (std::size_t r = 0; r < rows_.size(); ++r)
            if (finish[r] == ServingFinishReason::None && rows_[r].has_logits && may_decide(rows_[r]))
            {
                decide(r);
                progressed = true;
            }

        // 4. Shared forwards: one decode forward over every request feeding its
        //    committed token, then one prefill transaction carrying ONE
        //    request's next prompt chunk (the oldest prefilling request the
        //    pool has room for). Decode rows are never padded to a chunk's width,
        //    and prompt chunks of different requests are never aggregated
        //    (design: one chunk per prefill transaction).
        struct Work
        {
            std::size_t r;
            std::vector<int> tokens;
        };
        std::vector<Work> decode_work;
        std::vector<Work> prefill_work;
        std::vector<std::size_t> mtp_rows; ///< Requests that decode in one MTP round this step.
        std::vector<int> mtp_depths;
        for (std::size_t r = 0; r < rows_.size(); ++r)
        {
            if (finish[r] != ServingFinishReason::None)
                continue;
            const Row &row = rows_[r];
            if (row.loading)
                continue; // its cached prefix is still on the way
            if (row.prompt_consumed < row.request.prompt.size())
            {
                auto chunk = std::min<std::size_t>(static_cast<std::size_t>(chunk_tokens_),
                    row.request.prompt.size() - row.prompt_consumed);
                if (pool)
                    chunk = pool->prefillChunk(row.slot, row.prompt_consumed, chunk);
                prefill_work.push_back(
                    {r, std::vector<int>(
                            row.request.prompt.begin() + static_cast<std::ptrdiff_t>(row.prompt_consumed),
                            row.request.prompt.begin() + static_cast<std::ptrdiff_t>(row.prompt_consumed + chunk))});
            }
            // A restored decision already consumed this step's grant. Do
            // not feed its token again until the next scheduling boundary.
            else if (row.needs_feed && may_decide(row) && !step_events.contains(row.request.id))
            {
                if (const int depth = mtpRoundDepth(rows_[r]); depth > 0)
                {
                    mtp_rows.push_back(r);
                    mtp_depths.push_back(depth);
                }
                else
                    decode_work.push_back({r, {row.last_token}});
            }
            // else blocked: waiting for a grant or a forced token
        }

        // Rows the pool leaves out keep their state and run in a later step.
        const auto planned = [&](const std::vector<Work> &requested) {
            std::vector<std::size_t> rows;
            std::vector<std::vector<int>> tokens;
            for (const auto &item : requested)
            {
                rows.push_back(item.r);
                tokens.push_back(item.tokens);
            }
            std::vector<Work> work;
            for (const std::size_t index : planRows(rows, tokens))
                work.push_back(requested[index]);
            return work;
        };

        // A pooled forward can be refused before anything is submitted. Every
        // slot is then unchanged, so only one request of that step fails.
        enum class ForwardOutcome { Ran, RefusedBeforeSubmission, Failed };
        auto run_forward = [&](const std::vector<Work> &work, const char *kind) -> ForwardOutcome {
            if (work.empty())
                return ForwardOutcome::Ran;
            progressed = true;
            std::vector<int> slots;
            std::vector<std::vector<int>> rows;
            slots.reserve(work.size());
            rows.reserve(work.size());
            for (const auto &item : work)
            {
                slots.push_back(rows_[item.r].slot);
                rows.push_back(item.tokens);
            }
            if (!executor_.forwardServingRows(slots, rows))
            {
                if (!executor_.servingStepRefusedBeforeSubmission())
                    return ForwardOutcome::Failed;
                // The newest request of the step yields; its peers continue.
                std::size_t victim = work.front().r;
                for (const auto &item : work)
                    victim = std::max(victim, item.r);
                finish[victim] = ServingFinishReason::Error;
                finish_error[victim] = executor_.servingRowError().empty()
                    ? std::string("pooled KV pool is out of frames for this step")
                    : executor_.servingRowError();
                PerfStatsCollector::addCounter("serving", "pool_step_refusals", 1.0,
                    "serving_rows", "cpu");
                return ForwardOutcome::RefusedBeforeSubmission;
            }
            // PerfStats proof the serving-row path ran: one count per shared
            // forward and its live rows (decode rows are width one).
            PerfStatsCollector::addCounter("serving", kind, 1.0, "serving_rows", "cpu");
            std::size_t tokens = 0;
            for (const auto &row : rows)
                tokens += row.size();
            PerfStatsCollector::addCounter("serving", "forward_sequences", static_cast<double>(rows.size()),
                                           "serving_rows", "cpu");
            PerfStatsCollector::addCounter("serving", "forward_tokens", static_cast<double>(tokens),
                                           "serving_rows", "cpu");
            if (recorder_)
            {
                std::vector<const float *> row_logits;
                row_logits.reserve(work.size());
                for (std::size_t e = 0; e < work.size(); ++e)
                    row_logits.push_back(executor_.servingRowLogits(static_cast<int>(e)));
                recorder_->forwarded(slots, rows, row_logits, vocab_);
            }
            for (std::size_t e = 0; e < work.size(); ++e)
            {
                const std::size_t r = work[e].r;
                Row &row = rows_[r];
                row.cached_tokens += static_cast<int>(rows[e].size());
                const bool prefilling = row.prompt_consumed < row.request.prompt.size();
                if (prefilling)
                {
                    row.prompt_consumed += rows[e].size();
                    if (row.prompt_consumed < row.request.prompt.size())
                        continue; // still streaming its prompt
                    // The whole prompt is in this slot's KV: archive it.
                    if (!pool &&
                        !executor_.harvestServingRowPrefix(row.slot, row.prefix_admission, row.request.prompt))
                    {
                        finish[r] = ServingFinishReason::Error;
                        finish_error[r] = "Serving prefix harvest failed";
                        continue;
                    }
                }
                else
                {
                    row.needs_feed = false;
                }
                const float *logits = executor_.servingRowLogits(static_cast<int>(e));
                if (!logits)
                {
                    finish[r] = ServingFinishReason::Error;
                    finish_error[r] = "Serving row produced no logits";
                    continue;
                }
                if (prefilling && pool)
                    pool->publishTerminal(row.slot, {logits, static_cast<std::size_t>(vocab_)});
                std::copy(logits, logits + vocab_, decisionLogits(row.slot));
                row.has_logits = true;
                if (may_decide(row))
                    decide(r);
            }
            return ForwardOutcome::Ran;
        };

        MTPStepChannels mtp_channels{finish, finish_error,
            [&](const Row &row) -> ServingBatchEvent & { return event_of(row); }};
        const auto run_prefill = [&] {
            for (const auto &item : prefill_work)
                if (const auto work = planned({item}); !work.empty())
                    return run_forward(work, "prefill_forwards");
            return ForwardOutcome::Ran;
        };
        if (run_forward(planned(decode_work), "decode_forwards") == ForwardOutcome::Failed ||
            !runMTPWindow(mtp_rows, mtp_depths, mtp_channels) || run_prefill() == ForwardOutcome::Failed)
        {
            // A failed shared forward leaves every resident slot's state
            // unknown: fail all resident and queued requests and seal.
            const auto detail = executor_.servingRowError();
            return sealAll(detail.empty() ? std::string("Serving forward failed") : detail, events);
        }

        for (const std::size_t r : mtp_rows)
            progressed |= !rows_[r].held;
        for (const auto reason : finish)
            progressed |= reason != ServingFinishReason::None;
        if (!progressed && pool && !pool->busy() && !rows_.empty() &&
            std::all_of(rows_.begin(), rows_.end(), [](const Row &row) { return row.loading || row.held; }))
        {
            // The completion plan rules this out. If it happens anyway, no
            // request may wait forever: the newest one gives its pages back.
            finish.back() = ServingFinishReason::Error;
            finish_error.back() = "the paged KV pool cannot give any running request its next page";
            progressed = true;
        }
        stalled_ = !progressed;

        // 5. Retirement frees each finished request's slot. Every finished
        //    request keeps its real terminal event; a slot that cannot be
        //    emptied may still hold state, so afterwards the session seals
        //    (failing only the still-live requests).
        std::string reset_failure;
        for (std::size_t r = rows_.size(); r-- > 0;)
        {
            if (finish[r] == ServingFinishReason::None)
                continue;
            Row &row = rows_[r];
            auto &event = event_of(row);
            event.finish = finish[r];
            event.mtp = mtpReport(row);
            if (finish[r] == ServingFinishReason::Error)
                event.error = finish_error[r];
            // Only a successful request owns a complete prompt checkpoint.
            // Reset drops cancelled and failed holders without publication.
            // Trying to retain an incomplete prefill would seal unrelated rows.
            const bool completed = finish[r] == ServingFinishReason::Length ||
                                   finish[r] == ServingFinishReason::Stop;
            if (std::string detail; completed && pool && !pool->retire(row.slot, detail))
            {
                event.finish = ServingFinishReason::Error;
                event.error = "Serving slot " + std::to_string(row.slot) + " pooled demotion refused" +
                    (detail.empty() ? std::string{} : ": " + detail);
                if (reset_failure.empty()) reset_failure = event.error;
            }
            if (!executor_.resetServingRow(row.slot) && reset_failure.empty())
                reset_failure = "Serving slot " + std::to_string(row.slot) + " could not be reset";
            slot_busy_[static_cast<std::size_t>(row.slot)] = false;
            rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(r));
            PerfStatsCollector::addCounter("serving", "row_retirements", 1.0, "serving_rows", "cpu");
        }
        if (!reset_failure.empty())
        {
            for (auto &[id, event] : step_events)
                events.push_back(std::move(event));
            step_events.clear();
            return sealAll(reset_failure, events);
        }
        return publish();
    }
} // namespace llaminar2
