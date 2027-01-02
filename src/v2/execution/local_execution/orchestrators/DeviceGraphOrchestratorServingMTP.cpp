/**
 * @file DeviceGraphOrchestratorServingMTP.cpp
 * @brief Seat-addressed MTP rounds on the pooled CPU serving route.
 *
 * Ownership. The serving session owns each request's sampler, verification
 * law, depth learner and output. This translation unit owns the model work
 * of one round on one seat, over the two page classes of that seat (main and
 * MTP-shifted history, both held by the serving seat owner) and the seat's
 * pending main hidden rows (CPUServingMTPState).
 *
 * Invariant at rest, for a seat with M committed main rows: the shifted
 * history holds the M - 1 pairs (h_i, t_{i+1}) of model convention
 * `MTPShiftedCacheOrigin::SuccessorPairsOnly`, and the hidden row h_{M-1}
 * waits as the seat's single pending row, because its successor token is
 * not decided yet. With `VisibleZeroHiddenTokenZero` a zero row waits before
 * the first token, so the history also holds the pair (0, t_0) and has M rows.
 * Every main forward on the seat restores the invariant:
 *  - a prompt chunk or plain decode row appends the pairs its tokens
 *    complete (forwardServingRows);
 *  - a proposal appends the pair (h_{M-1}, fed token) and reads the first
 *    draft from that row's predictor logits; further drafts chain inside a
 *    speculation scope that is withdrawn before return;
 *  - a verifier stages [fed token, drafts] on the main seat; its settlement
 *    publishes the accepted prefix and appends the pairs of the accepted
 *    drafts, leaving the last accepted row's hidden state pending.
 *
 * Recurrent layers of a hybrid model read the seat's live state during the
 * verifier and leave it unchanged. Their stages keep the state after every row,
 * and settlement makes the one after the last accepted row live.
 *
 * Grouping. Requests share the forwards of a round: one predictor forward
 * per draft position for all that still want a draft, and one verifier forward
 * for all with the same number of rows. Rows of different requests are never
 * padded to a common width.
 *
 * Arithmetic. Every row belongs to one seat, with its own position and pages.
 * Projections use the serial one-row decode program per row, and attention reads
 * the pages of one seat at a time, so a request computes the same bytes alone
 * and in company.
 */
#include "DeviceGraphOrchestrator.h"
#include "MTPGraphPolicyScopes.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/mtp/MTPSpecStatePublisher.h"
#include "execution/serving/CPUServingMTPState.h"
#include "execution/serving/PooledServingSlotOwner.h"
#include "models/qwen4exp/Qwen4ExpGraphExtension.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2
{
    using dgo_detail::ScopedGroupedMTPVerifierGraphPolicy;

    namespace
    {
        /** @brief Bind pooled shifted seats to the predictor transaction of one scope. */
        class ScopedPooledShiftedSeats
        {
        public:
            using Seats = std::vector<PooledKVBlockForward *>;
            ScopedPooledShiftedSeats(Seats &bound, Seats seats) : bound_(bound) { bound_ = std::move(seats); }
            ~ScopedPooledShiftedSeats() { bound_.clear(); }
            ScopedPooledShiftedSeats(const ScopedPooledShiftedSeats &) = delete;
            ScopedPooledShiftedSeats &operator=(const ScopedPooledShiftedSeats &) = delete;
        private:
            Seats &bound_;
        };
    } // namespace

    bool DeviceGraphOrchestrator::pooledServingMTP() const
    {
        return packed_cpu_serving_kv_ && graph_builder_ && state_.device_id.is_cpu() &&
               graph_builder_->config().mtp.enabled && retainsMTPGraphCapacity(graph_builder_->config().mtp);
    }

    IServingMTPExecutor *DeviceGraphOrchestrator::servingMTPExecutor()
    {
        return pooledServingMTP() ? this : nullptr;
    }

    int DeviceGraphOrchestrator::maxServingDraftDepth() const
    {
        return std::max(0, mtp_max_verifier_rows_ - 1);
    }

    int DeviceGraphOrchestrator::servingShiftedPosition(const PooledKVBlockForward &seat) const
    {
        // A pair sits at the position of its token. Row i has token i + 1, or token i after a zero start.
        return seat.position() + mtpShiftedPrefixOffset(graph_builder_->config().mtpShiftedCacheOrigin());
    }

    std::size_t DeviceGraphOrchestrator::servingShiftedRowGroup() const
    {
        // One predictor transaction is bounded by its retained condition rows
        // and by the input mailbox that carries its main hidden rows.
        const auto mailbox = state_.prefix_terminal_hidden ? state_.prefix_terminal_hidden->rows() : 0u;
        return std::min<std::size_t>(static_cast<std::size_t>(std::max(0, mtp_sidecar_condition_token_slot_width_)),
                                     mailbox);
    }

    void DeviceGraphOrchestrator::retireServingShiftedSidecarGraphs() noexcept
    {
        const auto retire = [](MTPSidecarGraphCache &cache) {
            if (!cache.pooled_seats.empty())
                cache.invalidate();
        };
        for (auto *cache : {&mtp_sidecar_depth0_cache_, &mtp_sidecar_depth0_device_token_cache_,
                            &mtp_sidecar_depth0_chained_cache_, &mtp_sidecar_depth0_chained_device_token_cache_,
                            &mtp_sidecar_depth0_kv_only_cache_, &mtp_sidecar_depth0_kv_only_device_token_cache_})
            retire(*cache);
        for (auto &cache : mtp_sidecar_depth0_kv_only_batch_caches_)
            if (cache)
                retire(*cache);
    }

    bool DeviceGraphOrchestrator::bindServingMTP(PooledServingSlotOwner *seats, CPUServingMTPState *state)
    {
        serving_verifier_slots_.clear();
        serving_verifier_lengths_.clear();
        serving_verifier_first_.clear();
        // Graphs bound to the previous session's seats never outlive them.
        retireServingShiftedSidecarGraphs();
        if (forward_engine_)
            forward_engine_->clearLastAllPositionVerifierForwardGraph();
        if (!seats && !state)
        {
            serving_mtp_seats_ = nullptr;
            serving_mtp_state_ = nullptr;
            return true;
        }
        const auto fail = [&](const char *reason) {
            serving_row_error_ = std::string("Pooled serving MTP cannot bind: ") + reason;
            LOG_ERROR("[DeviceGraphOrchestrator] " << serving_row_error_);
            return false;
        };
        if (!pooledServingMTP() || !seats || !state)
            return fail("the runner has no pooled MTP route or an owner is missing");
        const auto &config = graph_builder_->config();
        const auto &geometry = state->geometry();
        if (geometry.origin != config.mtpShiftedCacheOrigin() || geometry.residual_width != config.residualWidth() || geometry.verifier_rows != mtp_max_verifier_rows_ ||
            geometry.seats > state_.batch_size || seats->slots() > geometry.seats || maxServingDraftDepth() <= 0)
            return fail("the MTP state bank differs from the admitted verifier geometry");
        if (!ensureMTPTerminalHiddenBuffer(mtp_sidecar_condition_token_slot_width_))
            return fail("the predictor input mailbox is not admitted");
        serving_mtp_seats_ = seats;
        serving_mtp_state_ = state;
        return true;
    }

    bool DeviceGraphOrchestrator::runServingPredictor(std::span<const int> slots, TensorBase *hidden, BufferId hidden_id,
        std::span<const int32_t> tokens, bool kv_only, const char *context)
    {
        std::vector<PooledKVBlockForward *> seats;
        std::vector<int> positions;
        for (const int slot : slots)
        {
            seats.push_back(serving_mtp_seats_ ? serving_mtp_seats_->shiftedBindingFor(slot) : nullptr);
            if (!seats.back())
                throw std::logic_error("A pooled predictor row has no shifted seat");
            positions.push_back(servingShiftedPosition(*seats.back()));
        }
        ScopedPooledShiftedSeats binding(pooled_shifted_seats_, std::move(seats));
        return executeMTPDepth0Batched(tokens.data(), static_cast<int>(tokens.size() / slots.size()), hidden,
            positions.front(), context, kv_only, hidden_id, /*defer_final_sync=*/false,
            /*draft_condition_tokens_device=*/nullptr, /*draft_condition_ready_slot=*/0,
            /*draft_condition_ready_is_target=*/false, static_cast<int>(slots.size()), positions.data());
    }

    bool DeviceGraphOrchestrator::runServingShiftedRows(std::span<const int> slots,
        std::span<const std::span<const float>> hidden, std::span<const int32_t> tokens, bool kv_only)
    {
        const std::size_t width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        const auto rows = slots.empty() ? 0u : tokens.size() / slots.size();
        if (!rows || tokens.size() != rows * slots.size() || hidden.size() != slots.size() ||
            tokens.size() > servingShiftedRowGroup() || (!kv_only && rows != 1))
            throw std::logic_error("Pooled shifted rows lack their seat, hidden rows or admitted width");
        // The predictor reads its hidden rows from the persistent input
        // mailbox. The copies complete before the publication edge, so the
        // graph never sees a partial row.
        state_.mtp_terminal_hidden_publication.invalidate();
        auto *mailbox = state_.prefix_terminal_hidden->mutable_data();
        for (const auto &own : hidden)
        {
            if (own.size() != rows * width)
                throw std::logic_error("Pooled shifted rows need one main hidden row per token");
            mailbox = std::copy(own.begin(), own.end(), mailbox);
        }
        state_.mtp_terminal_hidden_publication.publishServingRows();
        return runServingPredictor(slots, state_.prefix_terminal_hidden.get(), BufferId::PREFIX_TERMINAL_HIDDEN, tokens,
            kv_only, kv_only ? "pooled_serving_shifted_rows" : "pooled_serving_draft");
    }

    bool DeviceGraphOrchestrator::appendServingShiftedAfterMain(int slot, std::span<const int32_t> tokens,
        std::span<const float> hidden)
    {
        const std::size_t width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        const std::size_t rows = tokens.size();
        if (!rows || hidden.size() != rows * width)
            throw std::logic_error("Pooled shifted append needs one main hidden row per token");
        const auto append = [&](std::span<const float> own, std::span<const int32_t> next) {
            return runServingShiftedRows({&slot, 1}, {&own, 1}, next, true);
        };
        // The pending row's successor is the first token of this forward.
        if (serving_mtp_state_->pendingRows(slot) == 1 &&
            !append(serving_mtp_state_->pending(slot), tokens.first(1)))
            return false;
        if (serving_mtp_state_->pendingRows(slot) > 1)
            throw std::logic_error("Pooled shifted history has more than one row without a successor");
        // Row i of this forward pairs with token i + 1; the last row waits.
        const std::size_t group = servingShiftedRowGroup();
        for (std::size_t first = 0; first + 1 < rows;)
        {
            const std::size_t count = std::min(group, rows - 1 - first);
            if (!append(hidden.subspan(first * width, count * width), tokens.subspan(first + 1, count)))
                return false;
            first += count;
        }
        serving_mtp_state_->setPending(slot, hidden.subspan((rows - 1) * width, width));
        return true;
    }

    bool DeviceGraphOrchestrator::proposeServingDrafts(std::span<const ServingDraftRequest> requests)
    {
        // The predictor of Qwen4exp is a graph of one request.
        const std::size_t group = qwen4exp::config(graph_builder_->config()) ? 1u : servingShiftedRowGroup();
        for (std::size_t first = 0; first < requests.size(); first += group)
            if (!proposeServingDraftGroup(requests.subspan(first, std::min(group, requests.size() - first))))
                return false;
        return true;
    }

    bool DeviceGraphOrchestrator::proposeServingDraftGroup(std::span<const ServingDraftRequest> requests)
    {
        std::vector<int> slots;
        std::vector<int32_t> tokens;
        std::vector<std::span<const float>> hidden;
        for (const auto &request : requests)
        {
            if (!serving_mtp_state_ || !serving_verifier_slots_.empty() || request.depth <= 0 ||
                request.depth > maxServingDraftDepth() || !request.select || !request.drafts ||
                serving_mtp_state_->pendingRows(request.slot) != 1)
            {
                serving_row_error_ = "Pooled MTP proposal requires a bound seat with one pending row and an admitted depth";
                return false;
            }
            request.drafts->clear();
            slots.push_back(request.slot);
            tokens.push_back(request.fed_token);
            hidden.push_back(serving_mtp_state_->pending(request.slot));
        }
        // A request that wants another draft, and the row of the last forward it follows.
        struct Chain
        {
            const ServingDraftRequest *request;
            std::size_t row;
        };
        std::vector<Chain> chains;
        for (std::size_t i = 0; i < requests.size(); ++i) chains.push_back({&requests[i], i});
        const auto vocab = static_cast<std::size_t>(state_.vocab_size);
        // Chooses the draft of every row, and keeps the requests that go on.
        const auto choose = [&](int index) -> bool {
            const float *logits = mtpLogits();
            if (!logits) return false;
            std::vector<Chain> next;
            for (std::size_t row = 0; row < chains.size(); ++row)
            {
                const auto &request = *chains[row].request;
                const auto draft = request.select(index, std::span<const float>(logits + row * vocab, vocab));
                if (draft.token < 0 || draft.token >= state_.vocab_size) return false;
                request.drafts->push_back(draft.token);
                if (draft.more && index + 1 < request.depth) next.push_back({&request, row});
            }
            chains = std::move(next);
            return true;
        };
        // The pair (h_{M-1}, fed token) is committed history: the fed token
        // is decided output. Its predictor row also yields the first draft.
        if (!runServingShiftedRows(slots, hidden, tokens, false) || !choose(0))
            return false;
        for (const int slot : slots) serving_mtp_state_->keepPending(slot, 0);
        // Later drafts chain on the predictor's own hidden state. Their
        // rows are seat-private and withdrawn when the scopes close.
        std::vector<PooledKVBlockForward::SpeculationScope> scopes;
        scopes.reserve(chains.size());
        for (const auto &chain : chains)
        {
            auto scope = serving_mtp_seats_->shiftedBindingFor(chain.request->slot)->speculate();
            if (!scope)
            {
                serving_row_error_ = "Pooled MTP proposal could not retain its opening shifted root";
                return false;
            }
            scopes.push_back(std::move(*scope));
        }
        const auto found = state_.extension_buffers.find(BufferId::MTP_HIDDEN);
        if (!chains.empty() && (found == state_.extension_buffers.end() || !found->second))
            throw std::logic_error("Pooled MTP proposal has no predictor hidden output");
        const auto width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        for (int index = 1; !chains.empty(); ++index)
        {
            slots.clear();
            tokens.clear();
            for (const auto &chain : chains)
            {
                // The rows that go on move up over those that ended.
                auto *rows = found->second->mutable_data();
                if (chain.row != slots.size())
                    std::copy_n(rows + chain.row * width, width, rows + slots.size() * width);
                slots.push_back(chain.request->slot);
                tokens.push_back(chain.request->drafts->back());
            }
            if (!runServingPredictor(slots, found->second.get(), BufferId::MTP_HIDDEN, tokens, false, "pooled_serving_draft_chain") ||
                !choose(index))
                return false;
        }
        return true;
    }

    bool DeviceGraphOrchestrator::sharesVerifierAcrossDraftCounts() const
    {
        return graph_builder_ && graph_builder_->servesVerifierRowList();
    }

    bool DeviceGraphOrchestrator::forwardServingVerifier(std::span<const ServingVerifierRequest> requests)
    {
        serving_row_error_.clear();
        serving_verifier_lengths_.clear();
        serving_verifier_first_.clear();
        const bool row_list = requests.size() > 1 && sharesVerifierAcrossDraftCounts();
        std::vector<PooledKVBlockForward *> seats;
        std::vector<int> slots, counts;
        std::vector<int32_t> rows;
        bool valid = !requests.empty() && requests.size() <= static_cast<std::size_t>(state_.batch_size) &&
            serving_verifier_slots_.empty() && serving_mtp_seats_;
        for (std::size_t i = 0; valid && i < requests.size(); ++i)
        {
            const int count = static_cast<int>(requests[i].rows.size());
            slots.push_back(requests[i].slot);
            counts.push_back(count);
            rows.insert(rows.end(), requests[i].rows.begin(), requests[i].rows.end());
            seats.push_back(serving_mtp_seats_->bindingFor(requests[i].slot));
            valid = count >= 2 && count <= mtp_max_verifier_rows_ && (row_list || count == counts.front()) &&
                seats.back() && serving_mtp_state_->pendingRows(requests[i].slot) == 0 &&
                seats.back()->position() + count <= state_.max_seq_len;
        }
        if (!valid)
        {
            serving_row_error_ = "Pooled MTP verifier requires proposed seats and rows within the admitted envelope";
            return false;
        }
        ScopedGroupedMTPVerifierGraphPolicy verifier(graph_builder_.get(), &compute_all_position_logits_,
            &compute_row_indexed_all_position_logits_, &row_indexed_all_position_logits_row_count_,
            &mtp_verifier_outcome_graph_mode_, static_cast<int>(rows.size()), MTPVerifierOutcomeGraphMode::Disabled);
        if (!verifier.ready())
        {
            serving_row_error_ = "Pooled MTP verifier could not install the grouped verifier graph policy";
            return false;
        }
        // All rows of the seats: the forward stages them without committing.
        struct VerifierBinding
        {
            DeviceGraphOrchestrator &owner;
            ~VerifierBinding()
            {
                owner.pooled_verifier_forward_ = false;
                owner.setPooledDecodeBinding(nullptr);
                owner.setPooledDecodeGroup({});
                owner.serving_row_slots_.clear();
            }
        } binding{*this};
        pooled_verifier_forward_ = true;
        serving_row_slots_ = slots;
        serving_verifier_lengths_ = counts;
        state_.positions.clear();
        std::vector<std::vector<int>> tokens;
        for (std::size_t i = 0; i < seats.size(); ++i)
        {
            state_.positions.push_back(seats[i]->position());
            tokens.emplace_back(requests[i].rows.begin(), requests[i].rows.end());
        }
        // One row of the batch holds the rows of all requests, one request after the other.
        if (row_list) tokens = {std::vector<int>(rows.begin(), rows.end())};
        state_.sequence_lengths = state_.positions;
        serving_verifier_tokens_.assign(rows.begin(), rows.end());
        if (seats.size() == 1) setPooledDecodeBinding(seats.front());
        else setPooledDecodeGroup(seats);
        if (!forwardHostTokenBatchImpl(tokens, ForwardExecutionRole::GroupedMTPVerifier))
        {
            serving_row_error_ = "Pooled MTP verifier forward failed in the graph executor";
            return false;
        }
        const auto width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        if (!state_.hidden || state_.hidden->numel() < rows.size() * width)
            throw std::logic_error("Pooled MTP verifier did not stage its complete rows");
        // Every row's hidden state waits for its successor until settlement.
        int next = 0;
        for (std::size_t i = 0; i < slots.size(); ++i)
        {
            if (!seats[i]->ready() || seats[i]->stagedRows() != counts[i])
                throw std::logic_error("Pooled MTP verifier did not stage its complete rows");
            serving_verifier_first_.push_back(next);
            serving_mtp_state_->setPending(slots[i], std::span<const float>(
                state_.hidden->fp32_data() + static_cast<std::size_t>(next) * width, static_cast<std::size_t>(counts[i]) * width));
            next += counts[i];
        }
        serving_verifier_lengths_ = std::move(counts);
        serving_verifier_slots_ = std::move(slots);
        PerfStatsCollector::addCounter("mtp", "verifier_forwards", 1.0, "decode", "cpu");
        return true;
    }

    const float *DeviceGraphOrchestrator::servingVerifierLogits(int request, int row) const
    {
        if (request < 0 || static_cast<std::size_t>(request) >= serving_verifier_slots_.size() ||
            row < 0 || row >= serving_verifier_lengths_[static_cast<std::size_t>(request)])
            return nullptr;
        const float *base = getAllPositionLogits();
        return base ? base + static_cast<std::size_t>(serving_verifier_first_[static_cast<std::size_t>(request)] + row) * static_cast<std::size_t>(state_.vocab_size)
                    : nullptr;
    }

    bool DeviceGraphOrchestrator::settleServingVerifier(std::span<const int> accepted_rows)
    {
        const auto slots = std::exchange(serving_verifier_slots_, {});
        std::vector<PooledKVBlockForward *> seats;
        bool valid = !slots.empty() && accepted_rows.size() == slots.size();
        for (std::size_t i = 0; valid && i < slots.size(); ++i)
        {
            seats.push_back(serving_mtp_seats_->bindingFor(slots[i]));
            valid = seats.back() && accepted_rows[i] >= 1 && accepted_rows[i] <= seats.back()->stagedRows();
        }
        if (!valid)
        {
            serving_row_error_ = "Pooled MTP settlement names no staged verifier or an invalid accepted count";
            return false;
        }
        // The fed token and the accepted drafts become history together; the
        // rejected rows were never published.
        for (std::size_t i = 0; i < seats.size(); ++i) seats[i]->commit(accepted_rows[i]);
        if (servingSeatState())
        {
            MTPSpecStepPlanBatch plans{.ok = true, .request_count = static_cast<int>(slots.size())};
            std::vector<int> last_rows;
            for (int i = 0; i < plans.request_count; ++i)
            {
                const auto accepted = accepted_rows[static_cast<std::size_t>(i)];
                plans.steps.push_back({.request_index = i, .request_id = slots[static_cast<std::size_t>(i)],
                    .draft_count = serving_verifier_lengths_[static_cast<std::size_t>(i)],
                    .target_rows = serving_verifier_lengths_[static_cast<std::size_t>(i)] + 1, .accepted_count = accepted});
                last_rows.push_back(serving_verifier_first_[static_cast<std::size_t>(i)] + accepted - 1);
            }
            auto *graph = forward_engine_->uncachedVerifierGraph();
            if (!graph)
                throw std::logic_error("Pooled MTP settlement has no verifier graph with the recurrent states of its rows");
            const auto published = publishAcceptedMTPSpecStateFromVerifierRows(plans, last_rows.data(), *graph,
                state_.device_id, nullptr, /*require_captured_stage=*/true);
            if (!published.ok)
            {
                serving_row_error_ = published.error;
                return false;
            }
        }
        forward_engine_->clearLastAllPositionVerifierForwardGraph();
        // Pairs (h_{M+i}, accepted draft i + 1) complete the shifted history;
        // the last accepted row's hidden state waits for the next fed token.
        const auto width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        for (std::size_t i = 0; i < slots.size(); ++i)
        {
            const int slot = slots[i];
            const auto pairs = static_cast<std::size_t>(accepted_rows[i] - 1);
            const std::span<const float> hidden = serving_mtp_state_->pending(slot).first(pairs * width);
            const auto next = std::span<const int32_t>(serving_verifier_tokens_)
                .subspan(static_cast<std::size_t>(serving_verifier_first_[i]) + 1, pairs);
            if (pairs && !runServingShiftedRows({&slot, 1}, {&hidden, 1}, next, true))
                return false;
            serving_mtp_state_->setPending(slot, serving_mtp_state_->pending(slot).subspan(pairs * width, width));
        }
        return true;
    }
} // namespace llaminar2
