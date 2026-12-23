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
 * Arithmetic. Every call addresses one seat with its own rows, positions and
 * pages, so a request computes the same bytes alone and in company. The
 * verifier runs in the grouped-verifier role, whose projections use the
 * serial one-row decode program per row; its attention reads the seat's
 * pages through the pooled snapshot decoder.
 */
#include "DeviceGraphOrchestrator.h"
#include "MTPGraphPolicyScopes.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/mtp/MTPSpecStatePublisher.h"
#include "execution/serving/CPUServingMTPState.h"
#include "execution/serving/PooledServingSlotOwner.h"
#include "utils/Logger.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2
{
    using dgo_detail::ScopedGroupedMTPVerifierGraphPolicy;

    namespace
    {
        /** @brief Bind a pooled shifted seat to the predictor transactions of one scope. */
        class ScopedPooledShiftedBinding
        {
        public:
            ScopedPooledShiftedBinding(PooledKVBlockForward *&slot, PooledKVBlockForward *seat) noexcept
                : slot_(slot), previous_(slot) { slot_ = seat; }
            ~ScopedPooledShiftedBinding() { slot_ = previous_; }
            ScopedPooledShiftedBinding(const ScopedPooledShiftedBinding &) = delete;
            ScopedPooledShiftedBinding &operator=(const ScopedPooledShiftedBinding &) = delete;
        private:
            PooledKVBlockForward *&slot_;
            PooledKVBlockForward *previous_;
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
            if (cache.pooled_kv)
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
        serving_verifier_slot_ = -1;
        serving_verifier_rows_ = 0;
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
        if (!ensureMTPTerminalHiddenBuffer(mtp_max_verifier_rows_))
            return fail("the predictor input mailbox is not admitted");
        serving_mtp_seats_ = seats;
        serving_mtp_state_ = state;
        serving_verifier_tokens_.assign(static_cast<std::size_t>(mtp_max_verifier_rows_), 0);
        return true;
    }

    bool DeviceGraphOrchestrator::runServingShiftedRows(int slot, std::span<const float> hidden,
        std::span<const int32_t> tokens, bool kv_only)
    {
        auto *seat = serving_mtp_seats_ ? serving_mtp_seats_->shiftedBindingFor(slot) : nullptr;
        const std::size_t width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        const auto rows = tokens.size();
        if (!seat || !rows || hidden.size() != rows * width ||
            rows > servingShiftedRowGroup() || (!kv_only && rows != 1))
            throw std::logic_error("Pooled shifted rows lack their seat, hidden rows or admitted width");
        // The predictor reads its hidden rows from the persistent input
        // mailbox. The copy completes before the publication edge, so the
        // graph never sees a partial row.
        state_.mtp_terminal_hidden_publication.invalidate();
        std::copy(hidden.begin(), hidden.end(), state_.prefix_terminal_hidden->mutable_data());
        state_.mtp_terminal_hidden_publication.publishServingRows();
        const int position = servingShiftedPosition(*seat);
        ScopedPooledShiftedBinding binding(pooled_shifted_binding_, seat);
        return executeMTPDepth0Batched(tokens.data(), static_cast<int>(rows), state_.prefix_terminal_hidden.get(),
            position, kv_only ? "pooled_serving_shifted_rows" : "pooled_serving_draft", kv_only,
            BufferId::PREFIX_TERMINAL_HIDDEN, false);
    }

    bool DeviceGraphOrchestrator::appendServingShiftedAfterMain(int slot, std::span<const int32_t> tokens,
        std::span<const float> hidden)
    {
        const std::size_t width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        const std::size_t rows = tokens.size();
        if (!rows || hidden.size() != rows * width)
            throw std::logic_error("Pooled shifted append needs one main hidden row per token");
        // The pending row's successor is the first token of this forward.
        if (serving_mtp_state_->pendingRows(slot) == 1 &&
            !runServingShiftedRows(slot, serving_mtp_state_->pending(slot), tokens.first(1), true))
            return false;
        if (serving_mtp_state_->pendingRows(slot) > 1)
            throw std::logic_error("Pooled shifted history has more than one row without a successor");
        // Row i of this forward pairs with token i + 1; the last row waits.
        const std::size_t group = servingShiftedRowGroup();
        for (std::size_t first = 0; first + 1 < rows;)
        {
            const std::size_t count = std::min(group, rows - 1 - first);
            if (!runServingShiftedRows(slot, hidden.subspan(first * width, count * width),
                    tokens.subspan(first + 1, count), true))
                return false;
            first += count;
        }
        serving_mtp_state_->setPending(slot, hidden.subspan((rows - 1) * width, width));
        return true;
    }

    bool DeviceGraphOrchestrator::proposeServingDrafts(int slot, int32_t fed_token, int depth,
        const ServingDraftSelector &select, std::vector<int32_t> &drafts)
    {
        drafts.clear();
        if (!serving_mtp_state_ || serving_verifier_slot_ >= 0 || depth <= 0 || depth > maxServingDraftDepth() ||
            !select || serving_mtp_state_->pendingRows(slot) != 1)
        {
            serving_row_error_ = "Pooled MTP proposal requires a bound seat with one pending row and an admitted depth";
            return false;
        }
        auto *shifted = serving_mtp_seats_->shiftedBindingFor(slot);
        const auto vocab = static_cast<std::size_t>(state_.vocab_size);
        bool more = true;
        const auto draft_from_logits = [&](int index) -> bool {
            const float *logits = mtpLogits();
            if (!logits) return false;
            const auto draft = select(index, std::span<const float>(logits, vocab));
            drafts.push_back(draft.token);
            more = draft.more;
            return draft.token >= 0 && draft.token < state_.vocab_size;
        };
        // The pair (h_{M-1}, fed token) is committed history: the fed token
        // is decided output. Its predictor row also yields the first draft.
        const int32_t fed[1] = {fed_token};
        if (!runServingShiftedRows(slot, serving_mtp_state_->pending(slot), fed, false) || !draft_from_logits(0))
            return false;
        serving_mtp_state_->keepPending(slot, 0);
        if (depth > 1 && more)
        {
            // Later drafts chain on the predictor's own hidden state. Their
            // rows are seat-private and withdrawn when the scope closes.
            auto scope = shifted->speculate();
            if (!scope)
            {
                serving_row_error_ = "Pooled MTP proposal could not retain its opening shifted root";
                return false;
            }
            const auto found = state_.extension_buffers.find(BufferId::MTP_HIDDEN);
            if (found == state_.extension_buffers.end() || !found->second)
                throw std::logic_error("Pooled MTP proposal has no predictor hidden output");
            ScopedPooledShiftedBinding binding(pooled_shifted_binding_, shifted);
            for (int index = 1; index < depth && more; ++index)
            {
                const int32_t token = drafts.back();
                if (!executeMTPDepth0Batched(&token, 1, found->second.get(), servingShiftedPosition(*shifted),
                        "pooled_serving_draft_chain", false, BufferId::MTP_HIDDEN, false) ||
                    !draft_from_logits(index))
                    return false;
            }
            scope->close();
        }
        return true;
    }

    bool DeviceGraphOrchestrator::forwardServingVerifier(int slot, std::span<const int32_t> rows)
    {
        serving_row_error_.clear();
        serving_verifier_rows_ = 0;
        auto *seat = serving_mtp_seats_ ? serving_mtp_seats_->bindingFor(slot) : nullptr;
        if (!seat || serving_verifier_slot_ >= 0 || rows.size() < 2 ||
            rows.size() > static_cast<std::size_t>(mtp_max_verifier_rows_) ||
            serving_mtp_state_->pendingRows(slot) != 0 ||
            seat->position() + static_cast<int>(rows.size()) > state_.max_seq_len)
        {
            serving_row_error_ = "Pooled MTP verifier requires a proposed seat and rows within the admitted envelope";
            return false;
        }
        const int count = static_cast<int>(rows.size());
        ScopedGroupedMTPVerifierGraphPolicy verifier(graph_builder_.get(), &compute_all_position_logits_,
            &compute_row_indexed_all_position_logits_, &row_indexed_all_position_logits_row_count_,
            &mtp_verifier_outcome_graph_mode_, count, MTPVerifierOutcomeGraphMode::Disabled);
        if (!verifier.ready())
        {
            serving_row_error_ = "Pooled MTP verifier could not install the grouped verifier graph policy";
            return false;
        }
        // One seat, all rows: the forward stages them without committing.
        struct VerifierBinding
        {
            DeviceGraphOrchestrator &owner;
            ~VerifierBinding()
            {
                owner.pooled_verifier_forward_ = false;
                owner.setPooledDecodeBinding(nullptr);
                owner.serving_row_slots_.clear();
            }
        } binding{*this};
        setPooledDecodeBinding(seat);
        pooled_verifier_forward_ = true;
        serving_row_slots_.assign(1, slot);
        state_.positions.assign(1, seat->position());
        state_.sequence_lengths.assign(1, seat->position());
        std::copy(rows.begin(), rows.end(), serving_verifier_tokens_.begin());
        if (!forwardHostTokenBatchImpl({std::vector<int>(rows.begin(), rows.end())},
                                       ForwardExecutionRole::GroupedMTPVerifier))
        {
            serving_row_error_ = "Pooled MTP verifier forward failed in the graph executor";
            return false;
        }
        if (!seat->ready() || seat->stagedRows() != count || !state_.hidden ||
            state_.hidden->numel() < static_cast<std::size_t>(count) * graph_builder_->config().residualWidth())
            throw std::logic_error("Pooled MTP verifier did not stage its complete rows");
        // Every row's hidden state waits for its successor until settlement.
        const auto width = static_cast<std::size_t>(graph_builder_->config().residualWidth());
        serving_mtp_state_->setPending(slot,
            std::span<const float>(state_.hidden->fp32_data(), static_cast<std::size_t>(count) * width));
        serving_verifier_slot_ = slot;
        serving_verifier_rows_ = count;
        return true;
    }

    const float *DeviceGraphOrchestrator::servingVerifierLogits(int row) const
    {
        if (row < 0 || row >= serving_verifier_rows_)
            return nullptr;
        const float *base = getAllPositionLogits();
        return base ? base + static_cast<std::size_t>(row) * static_cast<std::size_t>(state_.vocab_size) : nullptr;
    }

    bool DeviceGraphOrchestrator::settleServingVerifier(int slot, int accepted_rows)
    {
        auto *seat = serving_mtp_seats_ ? serving_mtp_seats_->bindingFor(slot) : nullptr;
        if (!seat || slot != serving_verifier_slot_ || accepted_rows < 1 || accepted_rows > seat->stagedRows())
        {
            serving_row_error_ = "Pooled MTP settlement names no staged verifier or an invalid accepted count";
            return false;
        }
        // The fed token and the accepted drafts become history together; the
        // rejected rows were never published.
        seat->commit(accepted_rows);
        serving_verifier_slot_ = -1;
        if (servingSeatState())
        {
            const MTPSpecStepPlan plan{.request_index = 0, .request_id = slot, .draft_count = serving_verifier_rows_,
                .target_rows = serving_verifier_rows_ + 1, .accepted_count = accepted_rows};
            auto *graph = forward_engine_->uncachedVerifierGraph();
            if (!graph)
                throw std::logic_error("Pooled MTP settlement has no verifier graph with the recurrent states of its rows");
            const auto published = publishAcceptedMTPSpecStateFromVerifierRow(plan, accepted_rows - 1, *graph,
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
        const auto pairs = static_cast<std::size_t>(accepted_rows - 1);
        if (pairs && !runServingShiftedRows(slot, serving_mtp_state_->pending(slot).first(pairs * width),
                         std::span<const int32_t>(serving_verifier_tokens_).subspan(1, pairs), true))
            return false;
        const auto last = serving_mtp_state_->pending(slot).subspan(pairs * width, width);
        serving_mtp_state_->setPending(slot, last);
        return true;
    }
} // namespace llaminar2
