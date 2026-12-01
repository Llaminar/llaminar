/**
 * @file ServingContinuationManifest.cpp
 * @brief Continuation manifest implementation (session-sealed, single-use).
 */
#include "ServingContinuationManifest.h"

namespace llaminar2
{
bool ServingContinuationManifest::capture(std::uint64_t issuer_session_nonce,
    std::uint64_t request_id, int slot,
    const SamplingParams &sampling, std::vector<int32_t> prompt, int max_new_tokens,
    std::size_t prompt_consumed, int cached_tokens, int completion_tokens,
    int32_t last_token, bool needs_feed, bool has_logits, int grant,
    const std::vector<int32_t> &forced, bool cancelled, int cached_prompt_tokens,
    bool prefix_cache_enabled, bool prefix_supported, int prefix_block_size,
    std::uint64_t prefix_fingerprint_key,
    const std::vector<int32_t> &sampler_history,
    const std::vector<std::byte> &kv_payload, const Sampler::State *sampler_state,
    std::string *error, bool paced, const std::vector<int32_t> &stop_tokens)
{
    // Capture is the SOLE mint: full identity + the ORIGINAL policy are part
    // of the continuation at mint time, never patched later.
    if (request_id == 0 || slot < 0 || prompt.empty() || max_new_tokens <= 0)
    {
        if (error) *error = "continuation manifest requires a live request identity, a nonempty prompt and a positive output budget";
        return false;
    }
    if (cached_tokens < 0 || completion_tokens < 0 || completion_tokens > max_new_tokens ||
        prompt_consumed > prompt.size() || cached_prompt_tokens > prompt.size())
    {
        if (error) *error = "continuation manifest progress violates the admitted prompt/budget bounds";
        return false;
    }
    if (completion_tokens > 0 && last_token == 0 && cached_tokens == 0)
    {
        if (error) *error = "continuation manifest has committed output without KV progress";
        return false;
    }
    if (kv_payload.empty())
    {
        // A continuation without the ACTUAL executor KV payload is not a
        // complete continuation; refuse (the caller must export or defer).
        if (error) *error = "continuation manifest requires the executor KV payload";
        return false;
    }
    content_ = Content{};
    content_.issuer_session_nonce = issuer_session_nonce;
    content_.request_id = request_id;
    content_.slot = slot;
    content_.prompt = std::move(prompt);
    content_.max_new_tokens = max_new_tokens;
    content_.sampling = sampling;
    content_.prompt_consumed = prompt_consumed;
    content_.cached_tokens = cached_tokens;
    content_.completion_tokens = completion_tokens;
    content_.last_token = last_token;
    content_.needs_feed = needs_feed;
    content_.has_logits = has_logits;
    content_.grant = grant;
    content_.paced = paced;
    content_.stop_tokens = stop_tokens;
    content_.paced = paced;
    content_.stop_tokens = stop_tokens;
    content_.forced = forced;
    content_.cancelled = cancelled;
    content_.cached_prompt_tokens = cached_prompt_tokens;
    content_.prefix_cache_enabled = prefix_cache_enabled;
    content_.prefix_supported = prefix_supported;
    content_.prefix_block_size = prefix_block_size;
    content_.prefix_fingerprint_key = prefix_fingerprint_key;
    content_.sampler_prompt.clear();
    content_.sampler_decisions = sampler_history;
    content_.kv_payload = kv_payload;
    if (sampler_state)
        content_.sampler_state = *sampler_state; // Exact RNG/penalty/DRY state.
    captured_ = true;
    used_ = false;
    return true;
}

Sampler ServingContinuationManifest::restoreSampler() const
{
    Sampler sampler(content_.sampling.seed);
    // RESTORE THE EXACT TYPED STATE: the original RNG position, generated
    // token counts and DRY history are imported verbatim. Token replay cannot
    // reproduce the RNG position or the DRY ring contents (record_prompt_token
    // only inserts a zero count); the state is the only faithful continuation.
    sampler.importState(content_.sampler_state);
    return sampler;
}

bool ServingContinuationManifest::valid(std::string *error) const noexcept
{
    if (!captured_ || moved_from_)
    {
        if (error) *error = "continuation manifest has no captured content (moved-from or empty)";
        return false;
    }
    if (used_)
    {
        if (error) *error = "continuation manifest single-use seal is consumed; restore refused";
        return false;
    }
    if (content_.request_id == 0 || content_.slot < 0 ||
        content_.cached_tokens < 0 || content_.completion_tokens < 0 ||
        content_.max_new_tokens <= 0 || content_.prompt.empty())
    {
        if (error) *error = "continuation manifest fields violate their invariants";
        return false;
    }
    // Full progress/budget consistency (architecture-review item 7): RELATION
    // checks, never a sum that double-counts fed output. Prompt progress never
    // exceeds the ORIGINAL prompt; the output never exceeds the ORIGINAL
    // budget; the KV length (cached_tokens) can never exceed what was actually
    // fed: prompt consumed plus at most the committed output (a later token
    // may be committed before its KV write lands, so fed <= committed); KV
    // cannot be zero behind committed output (no fabricated continuation).
    if (content_.prompt_consumed > content_.prompt.size() ||
        content_.completion_tokens > content_.max_new_tokens ||
        content_.cached_prompt_tokens > content_.prompt.size() ||
        content_.cached_tokens >
            static_cast<int>(content_.prompt.size()) + content_.completion_tokens +
            (content_.needs_feed ? 1 : 0) ||
        (content_.completion_tokens > 0 && content_.cached_tokens == 0))
    {
        if (error) *error = "continuation manifest progress exceeds the original prompt/budget or lacks KV backing";
        return false;
    }
    // The sampler/RNG history is authoritative as captured: it is never
    // invented or repaired here. The manifest only requires that a request
    // with committed output has a matching sampler history WHEN THE LAW IS
    // RNG-bound (temperature > 0: each decision advances RNG); greedy history
    // is empty by construction and validated by re-execution, not fabrication.
    if (content_.completion_tokens > 0 && content_.sampling.temperature > 0.0f &&
        content_.sampler_decisions.size() != static_cast<std::size_t>(content_.completion_tokens))
    {
        if (error) *error = "continuation manifest sampler history disagrees with RNG-bound decisions";
        return false;
    }
    if (content_.cached_tokens == 0 &&
        (content_.prompt_consumed != 0 || content_.last_token != 0 ||
         content_.completion_tokens != 0))
    {
        if (error) *error = "continuation manifest has physical progress without KV backing";
        return false;
    }
    // The exported KV payload is the ONLY continuation proof: without it the
    // executor cannot restore the request's KV (no host-metadata fabrication).
    if (content_.kv_payload.empty())
    {
        if (error) *error = "continuation manifest has no executor KV payload";
        return false;
    }
    return true;
}
} // namespace llaminar2
