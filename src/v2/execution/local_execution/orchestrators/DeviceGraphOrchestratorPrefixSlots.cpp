/**
 * @file DeviceGraphOrchestratorPrefixSlots.cpp
 * @brief Prefix cache of a model that keeps whole conversations beside its live state (ICacheSequenceSlots).
 *
 * The storage tiers (PrefixStateCache) cannot hold them: their base is the RAM tier, every entry passes through the host, and a prompt is found by
 * its blocks. Here the model owns the copies as a root of its arena, which the plan prices with the rest of it, and PrefixSlotIndex knows
 * whose state they are. The request path of the runner and the coordination of several participants are the same for both.
 *
 * All copies run on the stream of the participant. TransferEngine orders them behind the last writer of each bank, and later readers behind them.
 */
#include "DeviceGraphOrchestratorInternal.h"

namespace llaminar2
{
namespace
{
/** @brief Slots live as long as the runner and its weights, and no placement changes a byte of them, so they share one namespace. */
constexpr std::uint64_t kSlotFingerprint = 1;
} // namespace

bool DeviceGraphOrchestrator::openPrefixSlots()
{
    if (prefix_slots_) return true;
    auto *const state = state_.kv_cache ? state_.kv_cache->auxiliaryState() : nullptr;
    auto *const copies = state ? state->sequenceSlots() : nullptr;
    if (!copies || !graph_builder_) return false;
    const auto &config = graph_builder_->config().prefix_cache;
    const auto *const logits = activeMainLogitsAreColumnParallel() ? state_.logits_local.get() : state_.logits.get();
    prefix_layout_ = {};
    prefix_layout_.device = state_.device_id;
    // The coordination counts blocks; a whole conversation is one.
    prefix_layout_.block_size = state_.kv_cache->max_seq_len();
    if (config.terminal_state == PrefixCacheTerminalStateMode::On && logits)
    {
        prefix_layout_.terminal_logits_bytes = fp32LogitsRowBytes(logits);
        prefix_layout_.includes_terminal_logits = true;
        if (prefix_layout_.terminal_logits_bytes == 0 || prefix_layout_.terminal_logits_bytes > copies->terminalLogits(0).capacity)
            throw std::logic_error("A prefix slot has no room for the logits of its last row");
    }
    prefix_slots_ = std::make_unique<PrefixSlotIndex>(copies->count(), prefix_layout_.block_size);
    LOG_INFO("[DeviceGraphOrchestrator] Prefix cache keeps " << copies->count() << " conversations on " << state_.device_id.toString() << ", each up to "
             << copies->liveBytes(prefix_layout_.block_size) / 1048576 << " MiB");
    return true;
}

PrefixLookupResult DeviceGraphOrchestrator::lookupPrefixSlot(const std::vector<int32_t> &tokens)
{
    PrefixLookupResult result;
    result.cache_enabled = result.supported = true;
    result.block_size = prefix_layout_.block_size;
    result.fingerprint_key = kSlotFingerprint;
    result.requires_terminal_hidden = false;
    result.requires_terminal_logits = prefix_layout_.includes_terminal_logits;
    auto &stats = prefix_cache_stats_;
    ++stats.lookups;
    const auto slot = prefix_slots_->find(tokens);
    if (!slot)
    {
        ++stats.misses;
        return result;
    }
    const auto copies = state_.kv_cache->auxiliaryState()->sequenceSlots()->terminalLogits(*slot);
    PrefixBlockHandle handle;
    handle.key = {.fingerprint = kSlotFingerprint, .block_index = *slot, .token_start = 0, .token_count = prefix_slots_->tokens(*slot)};
    handle.layout = prefix_layout_;
    handle.total_bytes = state_.kv_cache->auxiliaryState()->sequenceSlots()->liveBytes(handle.key.token_count) + prefix_layout_.terminal_logits_bytes;
    handle.has_terminal_logits = prefix_slots_->hasLogits(*slot);
    // The arena owns the memory; the handle only names it for this request.
    if (state_.device_id.is_gpu())
    {
        handle.tier = PrefixStorageTier::DeviceHot;
        handle.device_terminal_logits_allocation = std::shared_ptr<void>(std::shared_ptr<void>{}, copies.data);
    }
    else
    {
        handle.tier = PrefixStorageTier::Ram;
        handle.terminal_logits = copies.data;
    }
    result.cached_tokens = handle.key.token_count;
    result.has_terminal_logits = handle.has_terminal_logits;
    result.blocks.push_back(std::move(handle));
    ++(result.cached_tokens == static_cast<int>(tokens.size()) ? stats.hits : stats.partial_hits);
    ++stats.matched_blocks;
    stats.matched_tokens += static_cast<std::uint64_t>(result.cached_tokens);
    return result;
}

bool DeviceGraphOrchestrator::restorePrefixSlot(const PrefixLookupResult &hit, int seq_idx, void *stream)
{
    const auto &key = hit.blocks.back().key;
    if (hit.blocks.size() != 1 || prefix_slots_->tokens(key.block_index) != hit.cached_tokens || key.token_count != hit.cached_tokens) return false;
    PrefixArchivePublicationScope completion([&](PrefixArchiveCompletion) { return recordLivePrefixMutationReady(stream, "populate_prefix_slot"); });
    auto &copies = *state_.kv_cache->auxiliaryState()->sequenceSlots();
    copies.restore(key.block_index, hit.cached_tokens, stream);
    if (!state_.kv_cache->importModelStateFrontier(seq_idx, hit.cached_tokens, stream)) return false;
    prefix_slots_->use(key.block_index);
    state_.positions[seq_idx] = hit.cached_tokens;
    state_.sequence_lengths[seq_idx] = hit.cached_tokens;
    handleLivePrefixReplayStateAfterMutation(LivePrefixMutationReason::PrefixRestore, "populate_prefix_slot");
    completion.commit();
    PerfStatsCollector::addCounter("prefix_cache", "slot_restores", 1.0, "restore", state_.device_id.toString(),
                                   {{"tokens", std::to_string(hit.cached_tokens)}, {"bytes", std::to_string(copies.liveBytes(hit.cached_tokens))}});
    return true;
}

bool DeviceGraphOrchestrator::savePrefixSlot(const PrefixLookupResult &admission, const std::vector<int32_t> &tokens, int prompt_token_count)
{
    // The whole prompt came out of a slot, which still holds it.
    if (admission.cached_tokens == prompt_token_count) return true;
    void *const stream = explicitGPUStreamForOperation("savePrefixSlot");
    if (!waitForLiveInferenceStateReadyForObservation(stream, "save_prefix_slot", DeviceTimelineRole::PrefixCheckpointArchive)) return false;
    const std::span<const int32_t> prompt(tokens.data(), static_cast<std::size_t>(prompt_token_count));
    auto &copies = *state_.kv_cache->auxiliaryState()->sequenceSlots();
    // The slot is empty until its copy was submitted without an error.
    const auto content = prompt_token_count == prefix_slot_shared_tokens_ ? PrefixSlotContent::SharedBeginning : PrefixSlotContent::Conversation;
    const int slot = prefix_slots_->claim(prompt, content);
    copies.save(slot, prompt_token_count, stream);
    bool logits = false;
    if (prefix_layout_.includes_terminal_logits)
    {
        const auto row = currentPrefixArchiveLogits();
        if (!row) throw std::logic_error("A finished prompt has no logits for its prefix slot");
        const auto room = copies.terminalLogits(slot);
        const auto *const source = static_cast<const std::uint8_t *>(state_.device_id.is_gpu() ? row->tensor->gpu_data_ptr() : row->tensor->raw_data());
        if (!source || row->slice.byteCount() > room.capacity) throw std::logic_error("The logits of a finished prompt do not fit its prefix slot");
        if (!state_.device_id.is_gpu()) std::memcpy(room.data, source + row->slice.byteOffset(), row->slice.byteCount());
        else if (auto *const backend = getBackendFor(state_.device_id);
                 !backend || !backend->deviceCopyAsync(room.data, source + row->slice.byteOffset(), row->slice.byteCount(), state_.device_id.gpu_ordinal(), stream))
            throw std::runtime_error("The device refused to copy the logits of a finished prompt");
        logits = true;
    }
    if (!recordPrefixHarvestArchiveReady(stream, "save_prefix_slot")) return false;
    prefix_slots_->publish(slot, prompt, logits, content);
    auto &stats = prefix_cache_stats_;
    ++stats.stores;
    ++stats.inserts;
    stats.device_bytes = 0;
    for (int s = 0; s < prefix_slots_->count(); ++s)
        if (const int saved = prefix_slots_->tokens(s)) stats.device_bytes += copies.liveBytes(saved);
    PerfStatsCollector::addCounter("prefix_cache", "slot_saves", 1.0, "harvest", state_.device_id.toString(),
                                   {{"tokens", std::to_string(prompt_token_count)}, {"bytes", std::to_string(copies.liveBytes(prompt_token_count))}});
    return true;
}
} // namespace llaminar2
