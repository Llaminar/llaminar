/**
 * @file DeviceMTPPromptSuffixMath.h
 * @brief Shared host/device flat Prompt-Suffix Automaton (SAM) and live
 *        Track 77C/D `E'/T' > E/T` profitability gate for zero-host-sync
 *        captured-graph speculative decoding (H-14).
 *
 * Architecture & Ownership:
 * - Single source of truth compiled identically on CPU (host request-admission
 *   prompt builder + unit oracle), CUDA (`NativeConditionalGraph`), and ROCm
 *   (`HostScheduledCapturedTransactions`).
 * - Fixed-capacity flat arena storage (`BufferId::MTP_PROMPT_SUFFIX_AUTOMATON`):
 *   zero dynamic GPU allocation, zero pointers inside the serialized image
 *   (all links are 32-bit indices), zero host callbacks, zero non-terminal D2H.
 * - By Blumer et al. (1985), a SAM over `N >= 3` tokens has at most `2N - 1`
 *   states and at most `3N - 4` transitions. Using a single global power-of-2
 *   open-addressed hash table of capacity `hash_cap >= nextPow2(6 * N)` guarantees
 *   load factor `<= 50%` and `O(1)` lookup/extension without overflow tables.
 * - Committed-only mutation invariant: ONLY target-verified tokens from the
 *   canonical device response ledger (`response_tokens[synced..total)`) ever
 *   mutate the SAM. Provisional draft tokens use a stack-local cursor and are
 *   never written into the automaton.
 * - Target output identity (0-ULP greedy / exact stochastic): every emitted
 *   suffix proposal is verified by the unmodified target model.
 */

#pragma once

#include "kernels/common/DeviceGenerationControlLayout.h"
#include "kernels/common/SamplingMath.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_SAM_HD __host__ __device__ inline
#else
#define LLAMINAR_SAM_HD inline
#endif

namespace llaminar2::prompt_suffix
{
    inline constexpr uint32_t kDevicePromptSuffixMagic = 0x48313453u; // "H14S"
    inline constexpr uint32_t kDevicePromptSuffixVersion = 1u;
    inline constexpr int32_t kInvalidToken = -1;
    inline constexpr uint64_t kEmptyHashKey = ~uint64_t{0};
    inline constexpr int kMaxTrackedDraftSlots =
        sampling_math::DeviceGenerationPolicy::kMaximumSupportedDraftDepth; // 15

    /** @brief Gate lifecycle matching `MTPPromptSuffixGateState`. */
    enum DevicePromptSuffixGateState : uint32_t
    {
        kGateDisabled = 0u,
        kGateWarmupProbe = 1u,
        kGateEnabled = 2u,
        kGateSuppressed = 3u,
    };

    /**
     * @brief Compact 20-byte SAM node with intrusive singly-linked outgoing edge list.
     *
     * `first_edge` enables exact `O(out_degree)` edge cloning in `cloneState`
     * without scanning the global hash table; `out_degree` provides exact `O(1)`
     * Track 77D continuation ambiguity filtering.
     */
    struct DevicePromptSuffixState
    {
        int32_t len = 0;
        int32_t link = -1;
        int32_t first_end = -1;
        int32_t first_edge = -1;
        uint32_t out_degree = 0u;
    };

    static_assert(sizeof(DevicePromptSuffixState) == 20u);

    /** @brief Compact 12-byte transition pool entry. */
    struct DevicePromptSuffixEdge
    {
        int32_t token = kInvalidToken;
        int32_t next_state = -1;
        int32_t next_edge_in_state = -1;
    };

    static_assert(sizeof(DevicePromptSuffixEdge) == 12u);

    /**
     * @brief Fixed-size 64-byte-aligned control/telemetry header residing at byte 0
     *        of `BufferId::MTP_PROMPT_SUFFIX_AUTOMATON`.
     *
     * Conditional graph nodes (`IfDeviceWordNonZero` on CUDA) and the ROCm
     * ticket publisher bind directly to `next_suffix_active`, `next_neural_active`,
     * and `slot_neural_active[0..15]` at immutable offsets inside this header.
     */
    struct alignas(64) DevicePromptSuffixHeader
    {
        uint32_t magic = 0u;
        uint32_t version = 0u;
        uint32_t enabled = 0u; ///< 0 = disabled (neural-only bypass), 1 = active.

        // Live branch-selection predicates read by CUDA IF nodes & ROCm ticket publisher.
        // Declared early with stable offsets and 4-byte uint32 alignment.
        uint32_t next_suffix_active = 0u; ///< 1 iff next transaction skips neural sidecar.
        uint32_t next_neural_active = 1u; ///< 1 iff next transaction runs neural sidecar.
        uint32_t slot_neural_active[kMaxTrackedDraftSlots + 1] = {}; ///< Per-slot CUDA IF predicate (1 => run neural hop).
        int32_t scratch_proposals[kMaxTrackedDraftSlots + 1] = {};   ///< Spill-free device scratch for candidate burst.

        // Fixed buffer capacities (in elements) admitted at arena allocation.
        uint32_t max_tokens = 0u;
        uint32_t max_states = 0u;
        uint32_t max_edges = 0u;
        uint32_t hash_capacity = 0u; ///< Strictly power of two.
        uint32_t hash_mask = 0u;     ///< `hash_capacity - 1`.

        // Byte offsets from start of `BufferId::MTP_PROMPT_SUFFIX_AUTOMATON`.
        uint32_t history_offset_bytes = 0u;
        uint32_t states_offset_bytes = 0u;
        uint32_t edges_offset_bytes = 0u;
        uint32_t hash_keys_offset_bytes = 0u;
        uint32_t hash_vals_offset_bytes = 0u;
        uint32_t total_bytes = 0u;

        // Live committed SAM state (mutated ONLY by target-verified tokens).
        uint32_t committed_len = 0u;
        uint32_t num_states = 1u;
        uint32_t num_edges = 0u;
        int32_t last_state = 0;
        uint32_t synced_response_count = 0u; ///< High-water mark into `response_tokens[]`.
        uint32_t capacity_saturated = 0u;    ///< Set to 1 if committed stream exceeds `max_tokens`.

        // Immutable Track 77C/D policy parameters (published at request admission).
        uint32_t min_match_length = 3u;
        uint32_t max_distinct_continuations = 0u; ///< 0 = disabled (earliest-occurrence oracle).
        uint32_t max_suffix_hops = 15u;
        uint32_t warmup_transactions = 4u;
        uint32_t cooldown_transactions = 8u;
        float verifier_base_ms = 12.0f;
        float neural_hop_ms = 0.55f;
        float suffix_probe_ms = 0.004f;
        float min_suffix_precision = 0.35f;
        float min_throughput_gain_ratio = 0.0f;

        // Live Track 77C/D profitability gate state.
        uint32_t gate_state = kGateWarmupProbe;
        uint32_t cooldown_remaining = 0u;
        uint32_t current_tx_was_suffix = 0u;
        uint32_t current_tx_suffix_hits = 0u;
        uint32_t next_tx_suffix_hits = 0u;
        uint32_t window_active_txs = 0u;
        uint32_t window_suffix_hits = 0u;
        uint32_t window_suffix_accepted = 0u;
        float ema_neural_emitted = 3.0f;
        float ema_suffix_precision = 0.85f;
        double window_hybrid_emitted = 0.0;
        double window_hybrid_ms = 0.0;
        double window_baseline_emitted = 0.0;
        double window_baseline_ms = 0.0;

        // Cumulative device telemetry (observable at terminal readback / replay tests).
        uint64_t total_transactions = 0u;
        uint64_t suffix_transactions = 0u;
        uint64_t neural_transactions = 0u;
        uint64_t suppressed_transactions = 0u;
        uint64_t total_suffix_hits = 0u;
        uint64_t total_suffix_accepted = 0u;
        uint64_t total_short_burst_declines = 0u;
        uint64_t total_committed_tokens_ingested = 0u;
    };

    static_assert(alignof(DevicePromptSuffixHeader) == 64u);

    /** @brief Exact pre-admitted byte layout for a bounded flat device SAM. */
    struct DevicePromptSuffixLayout
    {
        uint32_t max_tokens = 0u;
        uint32_t max_states = 0u;
        uint32_t max_edges = 0u;
        uint32_t hash_capacity = 0u;
        uint32_t history_offset = 0u;
        uint32_t states_offset = 0u;
        uint32_t edges_offset = 0u;
        uint32_t hash_keys_offset = 0u;
        uint32_t hash_vals_offset = 0u;
        uint32_t total_bytes = 0u;

        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return total_bytes > static_cast<uint32_t>(sizeof(DevicePromptSuffixHeader)) &&
                   max_tokens > 0u &&
                   max_states > 1u &&
                   max_edges > 0u &&
                   hash_capacity > 0u &&
                   (hash_capacity & (hash_capacity - 1u)) == 0u;
        }

        [[nodiscard]] static constexpr uint32_t alignUp64(uint32_t bytes) noexcept
        {
            return (bytes + 63u) & ~63u;
        }

        [[nodiscard]] static constexpr uint32_t nextPow2(uint32_t v) noexcept
        {
            if (v <= 8u)
                return 8u;
            uint32_t p = 8u;
            while (p < v && p < (1u << 30u))
                p <<= 1u;
            return p;
        }

        /**
         * @brief Compute exact flat layout for `requested_max_tokens` committed tokens.
         *
         * Clamps `max_tokens` to `[1024, 69632]` (`64K + 4K` decode headroom) so
         * `-c 4096` uses `~0.70 MiB` and `-c 65536` uses `~11.8 MiB` VRAM, with
         * `hash_capacity >= 2 * max_edges` (`<= 50%` load factor).
         */
        [[nodiscard]] static constexpr DevicePromptSuffixLayout compute(uint32_t requested_max_tokens) noexcept
        {
            uint32_t n = requested_max_tokens;
            if (n < 1024u)
                n = 1024u;
            if (n > 69632u)
                n = 69632u;
            // Blumer upper bounds: |V| <= 2N - 1, |E| <= 3N - 4 (add small headroom).
            const uint32_t states = 2u * n + 4u;
            const uint32_t edges = 3u * n + 16u;
            const uint32_t hash_cap = nextPow2(2u * edges);

            DevicePromptSuffixLayout l{};
            l.max_tokens = n;
            l.max_states = states;
            l.max_edges = edges;
            l.hash_capacity = hash_cap;

            uint32_t off = alignUp64(static_cast<uint32_t>(sizeof(DevicePromptSuffixHeader)));
            l.history_offset = off;
            off = alignUp64(off + n * static_cast<uint32_t>(sizeof(int32_t)));
            l.states_offset = off;
            off = alignUp64(off + states * static_cast<uint32_t>(sizeof(DevicePromptSuffixState)));
            l.edges_offset = off;
            off = alignUp64(off + edges * static_cast<uint32_t>(sizeof(DevicePromptSuffixEdge)));
            l.hash_keys_offset = off;
            off = alignUp64(off + hash_cap * static_cast<uint32_t>(sizeof(uint64_t)));
            l.hash_vals_offset = off;
            off = alignUp64(off + hash_cap * static_cast<uint32_t>(sizeof(int32_t)));
            l.total_bytes = off;
            return l;
        }
    };

    /** @brief Lightweight non-owning view over the flat SAM byte region. */
    struct DevicePromptSuffixView
    {
        DevicePromptSuffixHeader *header = nullptr;
        int32_t *history = nullptr;
        DevicePromptSuffixState *states = nullptr;
        DevicePromptSuffixEdge *edges = nullptr;
        uint64_t *hash_keys = nullptr;
        int32_t *hash_vals = nullptr;

        [[nodiscard]] LLAMINAR_SAM_HD bool valid() const noexcept
        {
            return header != nullptr &&
                   header->magic == kDevicePromptSuffixMagic &&
                   header->version == kDevicePromptSuffixVersion &&
                   header->hash_capacity > 0u &&
                   (header->hash_capacity & (header->hash_capacity - 1u)) == 0u;
        }
    };

    LLAMINAR_SAM_HD DevicePromptSuffixView makeView(void *base_ptr) noexcept
    {
        DevicePromptSuffixView v{};
        if (!base_ptr)
            return v;
        auto *bytes = static_cast<uint8_t *>(base_ptr);
        v.header = reinterpret_cast<DevicePromptSuffixHeader *>(bytes);
        if (v.header->magic != kDevicePromptSuffixMagic ||
            v.header->version != kDevicePromptSuffixVersion)
        {
            return v;
        }
        v.history = reinterpret_cast<int32_t *>(bytes + v.header->history_offset_bytes);
        v.states = reinterpret_cast<DevicePromptSuffixState *>(bytes + v.header->states_offset_bytes);
        v.edges = reinterpret_cast<DevicePromptSuffixEdge *>(bytes + v.header->edges_offset_bytes);
        v.hash_keys = reinterpret_cast<uint64_t *>(bytes + v.header->hash_keys_offset_bytes);
        v.hash_vals = reinterpret_cast<int32_t *>(bytes + v.header->hash_vals_offset_bytes);
        return v;
    }

    LLAMINAR_SAM_HD uint64_t makeHashKey(int32_t state_idx, int32_t token) noexcept
    {
        return (static_cast<uint64_t>(static_cast<uint32_t>(state_idx)) << 32u) |
               static_cast<uint64_t>(static_cast<uint32_t>(token));
    }

    LLAMINAR_SAM_HD uint32_t hashStateToken(uint64_t key) noexcept
    {
        // SplitMix64 finalizer — uniform avalanche for (state, token) pairs.
        key ^= key >> 30u;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27u;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31u;
        return static_cast<uint32_t>(key);
    }

    LLAMINAR_SAM_HD int32_t samFindEdge(
        const DevicePromptSuffixView &v,
        int32_t state_idx,
        int32_t token) noexcept
    {
        if (state_idx < 0 || token < 0)
            return -1;
        const uint64_t key = makeHashKey(state_idx, token);
        const uint32_t mask = v.header->hash_mask;
        uint32_t slot = hashStateToken(key) & mask;
        for (uint32_t probes = 0u; probes <= mask; ++probes)
        {
            const uint64_t k = v.hash_keys[slot];
            if (k == key)
            {
                const int32_t edge_idx = v.hash_vals[slot];
                return (edge_idx >= 0) ? v.edges[edge_idx].next_state : -1;
            }
            if (k == kEmptyHashKey)
                return -1;
            slot = (slot + 1u) & mask;
        }
        return -1;
    }

    /** @brief Insert or update `(state_idx, token) -> dest_state` in O(1) amortized time. */
    LLAMINAR_SAM_HD bool samSetEdge(
        DevicePromptSuffixView &v,
        int32_t state_idx,
        int32_t token,
        int32_t dest_state) noexcept
    {
        const uint64_t key = makeHashKey(state_idx, token);
        const uint32_t mask = v.header->hash_mask;
        uint32_t slot = hashStateToken(key) & mask;
        for (uint32_t probes = 0u; probes <= mask; ++probes)
        {
            const uint64_t k = v.hash_keys[slot];
            if (k == key)
            {
                const int32_t edge_idx = v.hash_vals[slot];
                if (edge_idx >= 0)
                {
                    v.edges[edge_idx].next_state = dest_state;
                    return true;
                }
                return false;
            }
            if (k == kEmptyHashKey)
            {
                if (v.header->num_edges >= v.header->max_edges)
                {
                    v.header->capacity_saturated = 1u;
                    return false;
                }
                const int32_t edge_idx = static_cast<int32_t>(v.header->num_edges++);
                v.edges[edge_idx].token = token;
                v.edges[edge_idx].next_state = dest_state;
                v.edges[edge_idx].next_edge_in_state = v.states[state_idx].first_edge;
                v.states[state_idx].first_edge = edge_idx;
                ++v.states[state_idx].out_degree;
                v.hash_keys[slot] = key;
                v.hash_vals[slot] = edge_idx;
                return true;
            }
            slot = (slot + 1u) & mask;
        }
        v.header->capacity_saturated = 1u;
        return false;
    }

    /**
     * @brief Online linear-time SAM extension for ONE committed token.
     *
     * Bit-for-bit identical in structure and `first_end` earliest-occurrence
     * semantics to `MTPPromptSuffixAutomaton::appendCommittedToken`.
     * Fails closed by marking `capacity_saturated = 1` if fixed arena bounds are reached.
     */
    LLAMINAR_SAM_HD bool samExtendCommittedToken(
        DevicePromptSuffixView &v,
        int32_t token) noexcept
    {
        if (token < 0 || v.header->capacity_saturated != 0u)
            return false;
        if (v.header->committed_len >= v.header->max_tokens ||
            v.header->num_states + 2u > v.header->max_states)
        {
            v.header->capacity_saturated = 1u;
            return false;
        }

        const int32_t pos = static_cast<int32_t>(v.header->committed_len);
        v.history[pos] = token;
        v.header->committed_len = static_cast<uint32_t>(pos + 1);
        ++v.header->total_committed_tokens_ingested;

        const int32_t cur = static_cast<int32_t>(v.header->num_states++);
        v.states[cur].len = v.states[v.header->last_state].len + 1;
        v.states[cur].link = 0;
        v.states[cur].first_end = pos;
        v.states[cur].first_edge = -1;
        v.states[cur].out_degree = 0u;

        int32_t p = v.header->last_state;
        while (p != -1 && samFindEdge(v, p, token) == -1)
        {
            if (!samSetEdge(v, p, token, cur))
                return false;
            p = v.states[p].link;
        }

        if (p == -1)
        {
            v.states[cur].link = 0;
        }
        else
        {
            const int32_t q = samFindEdge(v, p, token);
            if (v.states[p].len + 1 == v.states[q].len)
            {
                v.states[cur].link = q;
            }
            else
            {
                const int32_t clone = static_cast<int32_t>(v.header->num_states++);
                v.states[clone].len = v.states[p].len + 1;
                v.states[clone].link = v.states[q].link;
                v.states[clone].first_end = v.states[q].first_end;
                v.states[clone].first_edge = -1;
                v.states[clone].out_degree = 0u;

                // Clone outgoing transitions of `q` into `clone`.
                for (int32_t e = v.states[q].first_edge; e >= 0; e = v.edges[e].next_edge_in_state)
                {
                    if (!samSetEdge(v, clone, v.edges[e].token, v.edges[e].next_state))
                        return false;
                }

                while (p != -1 && samFindEdge(v, p, token) == q)
                {
                    if (!samSetEdge(v, p, token, clone))
                        return false;
                    p = v.states[p].link;
                }
                v.states[q].link = clone;
                v.states[cur].link = clone;
            }
        }
        v.header->last_state = cur;
        return true;
    }

    /** @brief Stack-local provisional cursor (never mutates committed SAM). */
    struct DevicePromptSuffixCursor
    {
        int32_t state = 0;
        uint32_t match_len = 0u;
    };

    LLAMINAR_SAM_HD void samAdvanceProvisional(
        const DevicePromptSuffixView &v,
        DevicePromptSuffixCursor &cursor,
        int32_t token) noexcept
    {
        if (token < 0)
        {
            cursor.state = 0;
            cursor.match_len = 0u;
            return;
        }
        int32_t s = cursor.state;
        uint32_t l = cursor.match_len;
        while (s != -1 && samFindEdge(v, s, token) == -1)
        {
            s = v.states[s].link;
            l = (s >= 0) ? static_cast<uint32_t>(v.states[s].len) : 0u;
        }
        if (s == -1)
        {
            cursor.state = 0;
            cursor.match_len = 0u;
        }
        else
        {
            cursor.state = samFindEdge(v, s, token);
            cursor.match_len = l + 1u;
        }
    }

    /**
     * @brief Probe longest committed suffix at `cursor` satisfying Track 77D policy.
     * @return Proposed next token ID (`>= 0`) on hit, or `kInvalidToken` (`-1`) on miss.
     */
    LLAMINAR_SAM_HD int32_t samProbeOnce(
        const DevicePromptSuffixView &v,
        const DevicePromptSuffixCursor &cursor) noexcept
    {
        const uint32_t n = v.header->committed_len;
        const uint32_t min_len = v.header->min_match_length;
        const uint32_t max_deg = v.header->max_distinct_continuations;
        if (n < min_len || cursor.match_len < min_len)
            return kInvalidToken;

        int32_t s = cursor.state;
        uint32_t l = cursor.match_len;
        while (s > 0 && l >= min_len)
        {
            const DevicePromptSuffixState &st = v.states[s];
            const int32_t end_pos = st.first_end;
            if (end_pos >= 0 && static_cast<uint32_t>(end_pos + 1) < n)
            {
                if (max_deg == 0u || st.out_degree <= max_deg)
                {
                    return v.history[end_pos + 1];
                }
            }
            s = st.link;
            l = (s > 0) ? static_cast<uint32_t>(v.states[s].len) : 0u;
        }
        return kInvalidToken;
    }

    /**
     * @brief Set all per-slot CUDA IF predicates & ROCm branch flags consistently.
     */
    LLAMINAR_SAM_HD void publishBranchPredicates(
        DevicePromptSuffixHeader *h,
        int active_depth,
        bool use_suffix,
        uint32_t suffix_hits) noexcept
    {
        h->next_suffix_active = use_suffix ? 1u : 0u;
        h->next_neural_active = use_suffix ? 0u : 1u;
        h->next_tx_suffix_hits = use_suffix ? suffix_hits : 0u;
        for (int slot = 0; slot <= kMaxTrackedDraftSlots; ++slot)
        {
            const bool run_neural_slot = (!use_suffix) && (slot < active_depth);
            h->slot_neural_active[slot] = run_neural_slot ? 1u : 0u;
        }
    }

    /**
     * @brief Exact Track 77C cross-multiplied profitability check for a candidate
     *        zero-neural suffix burst of `k` tokens vs `d` neural hops.
     *
     * Suffix burst beats pure neural iff:
     *   `(1 + k * p_s) * (V + d * c_n) > (1 + margin) * E_n * (V + c_s)`
     */
    LLAMINAR_SAM_HD bool suffixBurstBeatsNeural(
        const DevicePromptSuffixHeader *h,
        uint32_t k_suffix,
        int d_neural) noexcept
    {
        if (k_suffix == 0u || d_neural <= 0)
            return false;
        const double V = static_cast<double>(h->verifier_base_ms);
        const double cn = static_cast<double>(h->neural_hop_ms);
        const double cs = static_cast<double>(h->suffix_probe_ms);
        const double ps = static_cast<double>(h->ema_suffix_precision);
        const double En = static_cast<double>(h->ema_neural_emitted);
        const double margin = static_cast<double>(h->min_throughput_gain_ratio);

        const double E_suffix = 1.0 + static_cast<double>(k_suffix) * ps;
        const double T_neural = V + static_cast<double>(d_neural) * cn;
        const double T_suffix = V + cs;
        return (E_suffix * T_neural) > ((1.0 + margin) * En * T_suffix);
    }

    /**
     * @brief Probe up to `draft_depth` suffix tokens from the committed frontier
     *        (optionally advanced provisionally by an uncommitted leading condition
     *        token on Tx 0 `PendingResponse`) and publish draft tokens + branch
     *        predicates for the NEXT transaction.
     */
    LLAMINAR_SAM_HD void samProbeAndPublishNextTransaction(
        DevicePromptSuffixView &v,
        int next_draft_depth,
        int32_t *draft_tokens_device,
        int draft_token_capacity,
        bool request_complete,
        int32_t provisional_prefix_token = kInvalidToken) noexcept
    {
        DevicePromptSuffixHeader *h = v.header;
        if (request_complete || h->enabled == 0u || h->capacity_saturated != 0u ||
            next_draft_depth <= 0 || next_draft_depth > kMaxTrackedDraftSlots ||
            !draft_tokens_device || draft_token_capacity < next_draft_depth)
        {
            publishBranchPredicates(h, next_draft_depth, false, 0u);
            return;
        }

        const bool gate_allows =
            (h->gate_state == kGateWarmupProbe || h->gate_state == kGateEnabled);
        if (!gate_allows)
        {
            publishBranchPredicates(h, next_draft_depth, false, 0u);
            return;
        }

        const uint32_t budget =
            (h->max_suffix_hops > 0u && h->max_suffix_hops < static_cast<uint32_t>(next_draft_depth))
                ? h->max_suffix_hops
                : static_cast<uint32_t>(next_draft_depth);

        DevicePromptSuffixCursor cursor{
            .state = h->last_state,
            .match_len = h->committed_len,
        };
        if (provisional_prefix_token >= 0)
            samAdvanceProvisional(v, cursor, provisional_prefix_token);
        uint32_t hits = 0u;
        for (uint32_t hop = 0u; hop < budget; ++hop)
        {
            const int32_t tok = samProbeOnce(v, cursor);
            if (tok == kInvalidToken)
                break;
            h->scratch_proposals[hits++] = tok;
            samAdvanceProvisional(v, cursor, tok);
        }

        if (hits == 0u)
        {
            publishBranchPredicates(h, next_draft_depth, false, 0u);
            return;
        }

        // Enforce Track 77C/D E'/T' > E/T profitability before skipping neural hops!
        // Short partial suffix bursts (e.g. k=1 when neural averages 3.8 tokens)
        // cleanly defer to full neural drafting to prevent Track 77D throughput loss.
        if (!suffixBurstBeatsNeural(h, hits, next_draft_depth))
        {
            ++h->total_short_burst_declines;
            publishBranchPredicates(h, next_draft_depth, false, 0u);
            return;
        }

        // Profitable suffix burst! Write draft tokens directly into the verifier's
        // persistent draft slot buffer and disable ALL neural draft hops for the
        // upcoming transaction. Any tail slots [hits..next_draft_depth) receive a
        // harmless valid token ID (0); the unmodified target verifier preserves
        // exact 0-ULP greedy / exact stochastic target identity on every row.
        for (uint32_t i = 0u; i < hits; ++i)
            draft_tokens_device[i] = h->scratch_proposals[i];
        for (int i = static_cast<int>(hits); i < next_draft_depth; ++i)
            draft_tokens_device[i] = 0;

        publishBranchPredicates(h, next_draft_depth, true, hits);
    }

    /**
     * @brief Update the live device-resident `E'/T' > E/T` profitability gate after
     *        one target-verified transaction commits, sync newly committed tokens
     *        from `response_tokens[]` into the SAM, and probe the NEXT transaction.
     *
     * Runs once per transaction on 1 GPU thread inside `MTPSpeculativeStatePublicationStage`
     * (after `commit_device_generation_speculative_transaction` updates `control` and
     * `response_tokens`). Latency: ~2-4 microseconds (`< 0.004 ms/tx`).
     */
    LLAMINAR_SAM_HD void samCommitTransactionAndProbeNext(
        void *sam_base_ptr,
        const int32_t *response_tokens_device,
        int response_token_capacity,
        const int *generation_control_device,
        const int *outcome_meta_device,
        int32_t *draft_tokens_device,
        int draft_token_capacity) noexcept
    {
        if (!sam_base_ptr || !generation_control_device || !outcome_meta_device)
            return;
        DevicePromptSuffixView v = makeView(sam_base_ptr);
        if (!v.valid())
            return;
        DevicePromptSuffixHeader *h = v.header;

        using namespace sampling_math;
        const bool ok = (generation_control_device[kDeviceGenerationControlOk] != 0) &&
                        (outcome_meta_device[kSpecBatchMetaOk] != 0);
        const bool complete =
            generation_control_device[kDeviceGenerationControlRequestComplete] != 0;
        const int next_depth =
            generation_control_device[kDeviceGenerationControlCurrentDraftDepth];

        if (!ok)
        {
            publishBranchPredicates(h, next_depth, false, 0u);
            return;
        }

        // 1. Account for the transaction that JUST finished executing.
        const bool ran_suffix = (h->next_suffix_active != 0u);
        const uint32_t ran_suffix_hits = ran_suffix ? h->next_tx_suffix_hits : 0u;
        h->current_tx_was_suffix = ran_suffix ? 1u : 0u;
        h->current_tx_suffix_hits = ran_suffix_hits;

        const int accepted_prefix =
            outcome_meta_device[kSpecBatchMetaAcceptedSpeculativePrefix];
        const int emitted_this_tx =
            generation_control_device[kDeviceGenerationControlLastTransactionEmittedTokenCount];
        const int tx_depth =
            generation_control_device[kDeviceGenerationControlLastTransactionDraftDepth];
        const double emitted_d = emitted_this_tx > 0 ? static_cast<double>(emitted_this_tx) : 1.0;

        ++h->total_transactions;
        if (ran_suffix)
        {
            ++h->suffix_transactions;
            const uint32_t suffix_acc =
                (accepted_prefix > 0)
                    ? (static_cast<uint32_t>(accepted_prefix) < ran_suffix_hits
                           ? static_cast<uint32_t>(accepted_prefix)
                           : ran_suffix_hits)
                    : 0u;
            h->total_suffix_hits += ran_suffix_hits;
            h->total_suffix_accepted += suffix_acc;

            // Update rolling suffix acceptance precision EMA (alpha = 0.25).
            if (ran_suffix_hits > 0u)
            {
                const float obs_prec =
                    static_cast<float>(suffix_acc) / static_cast<float>(ran_suffix_hits);
                h->ema_suffix_precision = 0.75f * h->ema_suffix_precision + 0.25f * obs_prec;
            }

            // Track 77C windowed E'/T' > E/T profitability accounting.
            ++h->window_active_txs;
            h->window_suffix_hits += ran_suffix_hits;
            h->window_suffix_accepted += suffix_acc;
            const double V = static_cast<double>(h->verifier_base_ms);
            const double cn = static_cast<double>(h->neural_hop_ms);
            const double cs = static_cast<double>(h->suffix_probe_ms);
            const int d = tx_depth > 0 ? tx_depth : 1;
            h->window_hybrid_emitted += emitted_d;
            h->window_hybrid_ms += (V + cs);
            h->window_baseline_emitted += static_cast<double>(h->ema_neural_emitted);
            h->window_baseline_ms += (V + static_cast<double>(d) * cn);

            if (h->window_active_txs >= h->warmup_transactions &&
                h->window_suffix_hits > 0u)
            {
                const double win_prec =
                    static_cast<double>(h->window_suffix_accepted) /
                    static_cast<double>(h->window_suffix_hits);
                const bool precision_ok = win_prec >= static_cast<double>(h->min_suffix_precision);
                const bool dominates =
                    (h->window_hybrid_emitted * h->window_baseline_ms) >
                    ((1.0 + static_cast<double>(h->min_throughput_gain_ratio)) *
                     h->window_baseline_emitted * h->window_hybrid_ms);

                if (precision_ok && dominates)
                {
                    h->gate_state = kGateEnabled;
                }
                else
                {
                    h->gate_state = kGateSuppressed;
                    h->cooldown_remaining = h->cooldown_transactions;
                }
                h->window_active_txs = 0u;
                h->window_suffix_hits = 0u;
                h->window_suffix_accepted = 0u;
                h->window_hybrid_emitted = 0.0;
                h->window_hybrid_ms = 0.0;
                h->window_baseline_emitted = 0.0;
                h->window_baseline_ms = 0.0;
            }
        }
        else
        {
            ++h->neural_transactions;
            // Track empirical neural baseline emitted tokens per transaction (alpha = 0.2).
            h->ema_neural_emitted =
                0.80f * h->ema_neural_emitted + 0.20f * static_cast<float>(emitted_d);
            if (h->gate_state == kGateSuppressed)
            {
                ++h->suppressed_transactions;
                if (h->cooldown_remaining > 0u)
                    --h->cooldown_remaining;
                if (h->cooldown_remaining == 0u)
                {
                    h->gate_state = kGateWarmupProbe;
                    // Reset optimistic precision seed for clean re-probe.
                    h->ema_suffix_precision = 0.85f;
                }
            }
        }

        // 2. Sync ONLY newly target-committed tokens from `response_tokens[]` into SAM.
        if (response_tokens_device && response_token_capacity > 0)
        {
            const int total_resp =
                generation_control_device[kDeviceGenerationControlResponseTokenCount];
            const int bounded_total =
                total_resp < response_token_capacity ? total_resp : response_token_capacity;
            for (int idx = static_cast<int>(h->synced_response_count); idx < bounded_total; ++idx)
            {
                const int32_t tok = response_tokens_device[idx];
                if (tok >= 0)
                    (void)samExtendCommittedToken(v, tok);
            }
            if (bounded_total > static_cast<int>(h->synced_response_count))
                h->synced_response_count = static_cast<uint32_t>(bounded_total);
        }

        // 3. Probe next transaction from updated committed frontier and publish predicates.
        //
        // Crucial serial-decode boundary invariant (SamplingMath.h):
        // - After a rejection (`NextLeadingCommittedOutputCount == 1`), the correction
        //   token was ALREADY appended to `response_tokens[]`, so `v.history` already
        //   ends at the next verifier condition token (`provisional_prefix = -1`).
        // - After an all-accepted or commit-boundary-clipped transaction
        //   (`NextLeadingCommittedOutputCount == 0` with `SampledTerminal != 0` or
        //   `CommitBoundaryClipped != 0`), the bonus/ready token in
        //   `outcome_meta_device[kSpecBatchMetaReadyToken]` is the next verifier row-0
        //   condition token, and will be appended to `response_tokens[]` on the NEXT
        //   transaction. Advance only the stack-local probe cursor by `ready_token`
        //   without mutating committed `v.history` (avoiding both off-by-1 drafts and
        //   double-commit on the next transaction).
        const bool has_unemitted_ready_token =
            (generation_control_device[kDeviceGenerationControlNextLeadingCommittedOutputCount] == 0) &&
            (outcome_meta_device[kSpecBatchMetaSampledTerminal] != 0 ||
             outcome_meta_device[kSpecBatchMetaCommitBoundaryClipped] != 0) &&
            (outcome_meta_device[kSpecBatchMetaReadyToken] >= 0);
        const int32_t provisional_prefix =
            has_unemitted_ready_token
                ? static_cast<int32_t>(outcome_meta_device[kSpecBatchMetaReadyToken])
                : kInvalidToken;
        samProbeAndPublishNextTransaction(
            v, next_depth, draft_tokens_device, draft_token_capacity, complete,
            provisional_prefix);
    }

    /**
     * @brief Device-side post-admission hook run once at request admission.
     *
     * Handles all three admission boundaries identically on CUDA and ROCm:
     * - `Fresh + AlreadyEmitted`: commits `T_0` (`first_condition_token_device[0]`),
     *   resets `synced_response_count = 0`, and probes Tx 0 from committed frontier.
     * - `Fresh + PendingResponse`: leaves `T_0` uncommitted (it will land at
     *   `response_tokens[0]` after Tx 0), resets `synced_response_count = 0`, and
     *   probes Tx 0 using a stack-local provisional cursor advanced by `T_0`.
     * - `ContinueResponse`: preserves committed prompt + prior-window SAM history,
     *   resets `synced_response_count = 0` for the new response ledger window, reads
     *   the preserved `CurrentDraftDepth` from `generation_control_device`, and
     *   probes from the committed frontier (plus provisional `first_condition_token`
     *   when the prior window ended on an unemitted all-accepted bonus token with
     *   `NextLeadingCommittedOutputCount == 0`).
     */
    LLAMINAR_SAM_HD void samInitializeAfterAdmission(
        void *sam_base_ptr,
        const int32_t *first_condition_token_device,
        const int *generation_control_device,
        int32_t *draft_tokens_device,
        int draft_token_capacity,
        bool append_first_condition_token,
        bool is_continue_response,
        bool allow_initial_probe,
        int initial_draft_depth) noexcept
    {
        if (!sam_base_ptr)
            return;
        DevicePromptSuffixView v = makeView(sam_base_ptr);
        if (!v.valid())
            return;
        v.header->synced_response_count = 0u;
        int32_t provisional_prefix = kInvalidToken;
        if (!is_continue_response && first_condition_token_device)
        {
            const int32_t tok = first_condition_token_device[0];
            if (append_first_condition_token)
            {
                if (tok >= 0)
                    (void)samExtendCommittedToken(v, tok);
            }
            else if (tok >= 0)
            {
                provisional_prefix = tok;
            }
        }
        else if (is_continue_response && first_condition_token_device && generation_control_device)
        {
            using namespace sampling_math;
            if (generation_control_device[kDeviceGenerationControlNextLeadingCommittedOutputCount] == 0)
            {
                const int32_t tok = first_condition_token_device[0];
                if (tok >= 0)
                    provisional_prefix = tok;
            }
        }
        int active_depth = initial_draft_depth;
        bool complete = false;
        if (generation_control_device)
        {
            using namespace sampling_math;
            if (generation_control_device[kDeviceGenerationControlOk] == 0)
            {
                publishBranchPredicates(v.header, active_depth, false, 0u);
                return;
            }
            const int ctrl_depth =
                generation_control_device[kDeviceGenerationControlCurrentDraftDepth];
            if (ctrl_depth > 0)
                active_depth = ctrl_depth;
            complete =
                generation_control_device[kDeviceGenerationControlRequestComplete] != 0;
        }
        if (allow_initial_probe && draft_tokens_device && draft_token_capacity >= active_depth)
        {
            samProbeAndPublishNextTransaction(
                v, active_depth, draft_tokens_device, draft_token_capacity,
                complete, provisional_prefix);
        }
        else
        {
            publishBranchPredicates(v.header, active_depth, false, 0u);
        }
    }

    /**
     * @brief Host-side builder producing a flat, upload-ready SAM image in `staging`.
     *
     * Reuses `staging` capacity across requests (zero steady-state heap churn).
     * Returns exact initialized byte count (`layout.total_bytes`).
     */
    inline size_t buildFlatPromptSuffixImage(
        std::span<const int32_t> prompt_tokens,
        const DevicePromptSuffixLayout &layout,
        bool enabled,
        int initial_draft_depth,
        std::vector<uint8_t> &staging,
        uint32_t min_match_length = 3u,
        uint32_t max_distinct_continuations = 0u,
        float verifier_base_ms = 12.0f,
        float neural_hop_ms = 0.55f)
    {
        staging.resize(layout.total_bytes);
        // Zero header + history/states/edges metadata; fill hash_keys with kEmptyHashKey (0xFF).
        std::memset(staging.data(), 0, layout.hash_keys_offset);
        std::memset(
            staging.data() + layout.hash_keys_offset,
            0xFF,
            static_cast<size_t>(layout.hash_capacity) * sizeof(uint64_t));
        std::memset(
            staging.data() + layout.hash_vals_offset,
            0xFF,
            static_cast<size_t>(layout.hash_capacity) * sizeof(int32_t));

        auto *h = reinterpret_cast<DevicePromptSuffixHeader *>(staging.data());
        h->magic = kDevicePromptSuffixMagic;
        h->version = kDevicePromptSuffixVersion;
        h->enabled = enabled ? 1u : 0u;
        h->max_tokens = layout.max_tokens;
        h->max_states = layout.max_states;
        h->max_edges = layout.max_edges;
        h->hash_capacity = layout.hash_capacity;
        h->hash_mask = layout.hash_capacity - 1u;
        h->history_offset_bytes = layout.history_offset;
        h->states_offset_bytes = layout.states_offset;
        h->edges_offset_bytes = layout.edges_offset;
        h->hash_keys_offset_bytes = layout.hash_keys_offset;
        h->hash_vals_offset_bytes = layout.hash_vals_offset;
        h->total_bytes = layout.total_bytes;

        h->committed_len = 0u;
        h->num_states = 1u;
        h->num_edges = 0u;
        h->last_state = 0;
        h->synced_response_count = 0u;
        h->capacity_saturated = 0u;

        // Track 77D production guardrail: enforce L_min >= 2.
        h->min_match_length = (min_match_length < 2u) ? 2u : min_match_length;
        h->max_distinct_continuations = max_distinct_continuations;
        h->max_suffix_hops = static_cast<uint32_t>(kMaxTrackedDraftSlots);
        h->warmup_transactions = 4u;
        h->cooldown_transactions = 8u;
        h->verifier_base_ms = verifier_base_ms;
        h->neural_hop_ms = neural_hop_ms;
        h->suffix_probe_ms = 0.004f;
        h->min_suffix_precision = 0.35f;
        h->min_throughput_gain_ratio = 0.0f;
        h->gate_state = enabled ? kGateWarmupProbe : kGateDisabled;
        h->ema_neural_emitted = 3.0f;
        h->ema_suffix_precision = 0.85f;

        DevicePromptSuffixView view = makeView(staging.data());
        view.states[0] = DevicePromptSuffixState{
            .len = 0, .link = -1, .first_end = -1, .first_edge = -1, .out_degree = 0u};

        // If prompt fills or exceeds capacity, keep a 512-token decode-headroom window
        // so live target-committed output tokens still extend the online SAM.
        const size_t max_prompt_ingest =
            (layout.max_tokens > 512u) ? static_cast<size_t>(layout.max_tokens - 512u)
                                       : static_cast<size_t>(layout.max_tokens);
        const size_t start_idx =
            (prompt_tokens.size() > max_prompt_ingest)
                ? (prompt_tokens.size() - max_prompt_ingest)
                : 0u;
        if (enabled)
        {
            for (size_t i = start_idx; i < prompt_tokens.size(); ++i)
            {
                if (prompt_tokens[i] >= 0)
                    (void)samExtendCommittedToken(view, prompt_tokens[i]);
            }
        }
        publishBranchPredicates(h, initial_draft_depth, false, 0u);
        return layout.total_bytes;
    }

} // namespace llaminar2::prompt_suffix
