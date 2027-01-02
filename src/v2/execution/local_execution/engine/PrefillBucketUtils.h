/**
 * @file PrefillBucketUtils.h
 * @brief Bucket selection and chunk planning helpers for prefill graph capture.
 *
 * The helpers in this file are deliberately host-only and side-effect free.
 * They let the forward engine, server paths, and tests agree on bucket
 * selection, padding boundaries, and chunk bookkeeping before any GPU graph
 * capture starts. Stateful model execution remains responsible for deciding
 * whether padded buckets are safe for a particular graph.
 */

#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{

    /**
     * @brief Result of mapping a real prompt length to a fixed prefill bucket.
     */
    struct PrefillBucketSelection
    {
        bool ok = false;              ///< True when a bucket was selected.
        int real_seq_len = 0;         ///< Number of real, non-padding tokens.
        int bucket_seq_len = 0;       ///< Fixed execution length selected for graph capture.
        bool exact = false;           ///< True when real_seq_len already equals bucket_seq_len.
        std::string error;            ///< Human-readable failure reason when ok is false.

        /// @brief Convenience conversion for success checks.
        explicit operator bool() const { return ok; }
    };

    /**
     * @brief Bookkeeping record for one chunked prefill execution.
     */
    struct PrefillChunkPlan
    {
        int token_offset = 0;                 ///< Offset of the first real token in the original prompt.
        int real_count = 0;                   ///< Real token count processed by this chunk.
        int bucket_seq_len = 0;               ///< Fixed execution length selected for this chunk.
        int chunk_index = 0;                  ///< Stable chunk ordinal within the scheduled real-token range.
        bool rebalance_allowed_after = false; ///< True when min real-token interval is satisfied at this boundary.
        bool rebalance_required_after = false; ///< True when max real-token interval forces maintenance here.
    };

    /**
     * @brief Explicit scheduler policy for graph-captured prefill chunks.
     *
     * The policy is phrased in real-token counts. Bucket padding is shape
     * material only and must not advance rebalance windows or histogram counts.
     */
    enum class PrefillChunkWidthPolicy { RetainedPadding, ExactRetained };

    /**
     * @brief Derive a bounded exact family from the admitted positive maximum.
     * @param maximum_rows Largest retained width, including non-power-of-two maxima.
     * @return Increasing powers of two followed by the exact maximum; empty for invalid input.
     */
    std::vector<int> exactPrefillGraphWidths(int maximum_rows);

    /**
     * @brief Resolve the same exact-family cache count for admission and retention.
     * @param maximum_rows Largest admitted exact width.
     * @param explicit_limit Optional caller-specified cache ceiling in physical graph identities.
     * @return Exact width count plus the existing reserved serving identities.
     * @throws std::invalid_argument For an invalid family or insufficient explicit ceiling.
     */
    std::size_t exactPrefillGraphCacheEntries(int maximum_rows, std::optional<int> explicit_limit = {});

    struct PrefillChunkSchedulerPolicy
    {
        /**
         * @brief Select economical shapes from a fully retained bucket family.
         * @param buckets Admitted graph inventory, not a new capture request.
         * @param real_start Absolute beginning of the live token range.
         * @param real_count Number of live tokens in that range.
         * @param width_policy Whether to pad a tail or tile it in exact retained widths.
         * @return Policy retaining the original physical width family.
         *
         * A long request needs multiple chunks, not one fixed physical shape.
         * Explicit single-shape transaction callers may still construct a
         * fixed interval separately; they must not discard this family's tails.
         */
        static PrefillChunkSchedulerPolicy forRetainedBucketFamily(
            const std::vector<int> &buckets, int real_start, int real_count,
            PrefillChunkWidthPolicy width_policy = PrefillChunkWidthPolicy::RetainedPadding);

        PrefillChunkWidthPolicy width_policy = PrefillChunkWidthPolicy::RetainedPadding; ///< Sealed physical-width law.
        std::vector<int> bucket_sizes;        ///< Candidate graph bucket lengths.
        int fixed_chunk_real_tokens = 0;      ///< Real-token interval per chunk; 0 uses the largest bucket (locks physical width).
        int adaptive_max_chunk_real_tokens = 0; ///< Optional balanced-PP real-token ceiling; 0 uses max bucket, tail keeps smallest retained bucket.
        int min_rebalance_interval_tokens = 0; ///< Real tokens before rebalance may run; 0 disables optional flag.
        int max_rebalance_interval_tokens = 0; ///< Real tokens before rebalance is required; 0 disables force flag.
        int real_token_start = 0;             ///< First real token offset covered by this schedule.
        int real_token_count = 0;             ///< Number of real tokens covered by this schedule.
        /**
         * Absolute [begin, end) position ranges no chunk boundary may split
         * (image blocks attend bidirectionally inside one forward). Sorted,
         * disjoint; a span longer than the chunk target fails planning.
         */
        std::vector<std::pair<int, int>> atomic_spans;
    };

    /**
     * @brief Derive an economical balanced-PP real-token chunk ceiling for medium multi-chunk prompts.
     *
     * When a prompt spans multiple concurrent balanced pipeline stages (at least 2 stages with
     * `min_layers / max_layers >= 0.75`, e.g. `C24/R24`, excluding asymmetric `C16/R32` and
     * strongly skewed `C42/R6`), greedy `max_bucket` chunking puts a full `512`-token chunk in
     * chunk 0 followed by a short remainder (e.g. `512 + 83`), creating a large first-chunk fill
     * bubble. Keeping the exact same chunk count `K = ceil(real_token_count / max_bucket)` (zero
     * extra weight-BW passes) and balancing chunks at an exact retained bucket ceiling (e.g.
     * `384 + 223`) cuts pipeline bubble on balanced PP topologies with zero new captures and zero
     * regression on `PP=1`, asymmetric/unbalanced PP, or long (`64K`) prompts.
     *
     * @return Positive real-token ceiling strictly below `max_bucket`, or `0` to keep greedy chunking.
     */
    int resolveBalancedPPPrefillChunkRealTokens(
        const std::vector<int> &stage_layer_counts,
        const std::vector<int> &bucket_sizes,
        int real_token_count,
        PrefillChunkWidthPolicy width_policy = PrefillChunkWidthPolicy::RetainedPadding);

    /**
     * @brief Derive an MoE-aware balanced real-token chunk size for hosted CPU pipeline prefill.
     *
     * CPU graphs execute exact live rows with zero padded arithmetic. Choosing balanced
     * microbatches around the MoE DRAM-reload/bubble knee `K ≈ sqrt((S - 1) * M / 64)`
     * eliminates redundant expert-weight reloads and tiny tail chunks while preserving full
     * inter-stage pipeline overlap across `S >= 2` balanced CPU stages.
     *
     * @return Positive balanced chunk size strictly below `real_token_count`, or `0` to keep default chunking.
     */
    int resolveBalancedCPUPPPrefillChunkRealTokens(
        const std::vector<int> &stage_layer_counts,
        const std::vector<int> &bucket_sizes,
        int real_token_count,
        PrefillChunkWidthPolicy width_policy = PrefillChunkWidthPolicy::RetainedPadding,
        const std::vector<double> &stage_compute_weights = {});

    /**
     * @brief Derive a balanced real-token chunk size for cross-host TCP CPU TP prefill.
     *
     * Over WAN/cross-host TCP, single AllReduce payloads above 2 MiB exceed Linux's
     * idle TCP receive-window autotuning threshold (`~1.5 MiB`) when using unpipelined
     * collective rings and incur extra WAN RTT zero-window stalls per layer. When the
     * small-rank pipelined P2P transport is active (`2..4` ranks in UPIBackend), it
     * already splits payloads into pipelined 1 MiB bidirectional fragments on the wire,
     * so slicing prefill into small chunks only multiplies MoE expert DRAM reloads and
     * returns `0`. Otherwise chunks stay balanced at `<= 1.25 MiB` per AllReduce using
     * the actual wire element width (`wire_element_bytes`).
     *
     * @return Positive balanced chunk size strictly below `real_token_count`, or `0` to keep default chunking.
     */
    int resolveCrossHostCPUTPPrefillChunkRealTokens(
        int d_model,
        const std::vector<int> &bucket_sizes,
        int real_token_count,
        PrefillChunkWidthPolicy width_policy = PrefillChunkWidthPolicy::RetainedPadding,
        std::size_t wire_element_bytes = sizeof(float),
        bool pipelined_p2p_transport = false);

    /**
     * @brief Result of applying PrefillChunkSchedulerPolicy.
     */
    struct PrefillChunkSchedule
    {
        bool ok = false;
        std::vector<PrefillChunkPlan> chunks;
        std::string error;

        explicit operator bool() const { return ok; }
    };

    struct PrefillChunkMaintenanceState
    {
        int chunk_index = 0;
        bool rebalance_requested = false;
        bool histograms_merged = false;
        bool manual_boundaries_complete = true;
        bool graph_capture_active = false;
        bool graph_replay_active = false;
        bool participants_at_same_boundary = true;
    };

    struct PrefillChunkMaintenanceDecision
    {
        bool ok = false;
        bool can_run = false;
        bool required = false;
        std::string reason;

        explicit operator bool() const { return ok; }
    };

    /**
     * @brief Host-owned inputs for one future `runPrefillChunk()` execution.
     *
     * This descriptor deliberately does not execute a graph. It packages the
     * data a graph runner needs: padded token IDs, absolute positions, and the
     * real/bucket shape metadata consumed by dynamic replay callbacks.
     */
    /**
     * @brief Authority that supplies token rows to a prepared prefill chunk.
     *
     * Host rows are owned and padded by `PrefillChunkExecutionInput`. Device
     * rows have already crossed the request-admission boundary into a stable,
     * fully initialized arena bank; the chunk then carries geometry only and
     * must preserve the exact device pointer from `ForwardInput`.
     */
    enum class PrefillChunkTokenAuthority
    {
        HostPaddedRows,
        DeviceResidentRows,
    };

    struct PrefillChunkExecutionInput
    {
        bool ok = false;                 ///< True when all buffers were built successfully.
        PrefillChunkTokenAuthority token_authority =
            PrefillChunkTokenAuthority::HostPaddedRows; ///< Sole token-row owner.
        int token_offset = 0;            ///< Offset of this chunk in the original prompt.
        int real_count = 0;              ///< Real tokens in this chunk.
        int bucket_seq_len = 0;          ///< Fixed graph execution length for this chunk.
        std::vector<int> token_ids;      ///< Host-owned padded rows; empty for resident device rows.
        std::vector<int> position_ids;   ///< Owned absolute position IDs [batch_size * bucket_seq_len].
        std::string error;               ///< Human-readable failure reason when ok is false.

        /// @brief Convenience conversion for success checks.
        explicit operator bool() const { return ok; }
    };

    /// @brief Returns the Tier 1 production bucket list for bounded padding overhead.
    std::vector<int> defaultPrefillGraphBuckets();

    /**
     * @brief Sort, deduplicate, and validate a bucket list.
     *
     * Non-positive entries are ignored. The returned list is strictly
     * increasing, making later selection deterministic even when an environment
     * variable lists buckets out of order.
     */
    std::vector<int> normalizePrefillGraphBuckets(const std::vector<int> &buckets);

    /**
     * @brief Return resident graph-row candidates in throughput-first order.
     *
     * Only configured buckets at or below @p max_rows are candidates. When a
     * valid context is shorter than every configured bucket, its exact length
     * is returned as the sole candidate so short-context execution remains
     * total without inventing intermediate capture shapes.
     *
     * @param buckets User/default captured-prefill bucket inventory.
     * @param max_rows Maximum rows permitted by the request context.
     * @return Unique positive candidates ordered from largest to smallest.
     */
    std::vector<int> residentPrefillGraphRowCandidates(
        const std::vector<int> &buckets,
        int max_rows);

    /**
     * @brief Return captured-prefill candidates bounded by a segment contract.
     *
     * Heterogeneous execution may keep a full logical context in KV/request
     * state while admitting only one smaller physical graph segment. This
     * helper makes that distinction explicit so memory planning never builds
     * a non-executable full-context workspace participant.
     *
     * @param buckets User/default captured-prefill bucket inventory.
     * @param max_context_rows Logical request/KV context capacity.
     * @param max_segment_rows Maximum rows in one physical graph transaction.
     * @return Throughput-first candidates no larger than either capacity, or
     *         an empty vector when either capacity is non-positive.
     */
    std::vector<int> segmentedPrefillGraphRowCandidates(
        const std::vector<int> &buckets,
        int max_context_rows,
        int max_segment_rows);

    /**
     * @brief Resolve the live prefill segment independently of shared graph capacity.
     *
     * MTP verifier rows and captured prefill rows may inhabit the same physical
     * graph arena, but they are different executable shapes. A larger MTP
     * capacity must never manufacture an extra prefill bucket. This helper is
     * the sole clamping rule used while admitting and later publishing the
     * prefill schedule.
     *
     * @param admitted_prefill_rows Prefill rows selected by capacity admission.
     * @param configured_segment_rows Declarative upper bound for one segment.
     * @return Positive admitted segment capacity, or zero for invalid inputs.
     */
    int resolvePrefillScheduleRowCapacity(
        int admitted_prefill_rows,
        int configured_segment_rows) noexcept;

    /**
     * @brief Restrict configured buckets to one resident graph-row capacity.
     *
     * The capacity itself is included as a final boundary when it is positive,
     * allowing contexts shorter than the smallest global default bucket to
     * remain total. The returned vector is sorted and deduplicated.
     */
    std::vector<int> prefillGraphBucketsAtOrBelowCapacity(
        const std::vector<int> &buckets,
        int resident_graph_rows);

    /**
     * @brief Select a cache-resident bucket ladder with minimum worst padding.
     *
     * The smallest and largest reachable buckets are retained. When the full
     * configured inventory exceeds @p maximum_bucket_count, dynamic programming
     * chooses the intermediate boundaries that minimize the worst multiplicative
     * padding jump, then the sum of all jumps. This makes a finite captured
     * graph cache a declared topology constraint instead of silently evicting
     * setup-certified graphs and recapturing them during serving.
     *
     * @param buckets User/default bucket inventory.
     * @param resident_graph_rows Largest admitted physical graph shape.
     * @param maximum_bucket_count Number of retained prefill identities.
     * @return Sorted non-empty ladder no larger than the cache budget, or empty
     *         when the row capacity/count is invalid.
     */
    std::vector<int> retainedPrefillGraphBucketLadder(
        const std::vector<int> &buckets,
        int resident_graph_rows,
        std::size_t maximum_bucket_count);

    /**
     * @brief Bound the raw-prompt bucket floor by resident graph capacity.
     *
     * The configured floor controls padding economy for ordinary contexts. A
     * smaller memory-planned context has no graph shape at that global floor,
     * so its exact resident capacity becomes the sole admissible padded
     * bucket. Returning the configured floor unchanged in that case creates an
     * impossible contract and would force an illegal eager fallback.
     *
     * @param configured_floor User/default minimum padded bucket length.
     * @param resident_graph_rows Maximum rows owned by the resident graph; a
     *        non-positive value means no capacity bound is available.
     * @return Positive effective floor shared by selection and graph preflight.
     */
    int effectivePrefillGraphMinimumPaddedBucketSeqLen(
        int configured_floor,
        int resident_graph_rows) noexcept;

    /**
     * @brief Resolve the exact raw-prompt bucket inventory for one resident graph.
     *
     * Forward graph selection and any sideband protocol that authenticates
     * physical row geometry must call this function. Keeping the capacity
     * bound and minimum-padding floor here prevents an outer transaction from
     * publishing the caller's real length while the forward engine captures a
     * different physical bucket.
     *
     * @param configured_buckets User/default captured-prefill buckets.
     * @param resident_graph_rows Maximum rows admitted by the memory plan.
     * @param configured_floor Minimum economical raw-prompt bucket.
     * @return Sorted unique buckets admitted by both bounds.
     */
    std::vector<int> rawPrefillGraphBucketsForResidentCapacity(
        const std::vector<int> &configured_buckets,
        int resident_graph_rows,
        int configured_floor);

    /**
     * @brief Resolve the cache-resident raw-prompt ladder from one accounting truth.
     *
     * This composes the capacity/floor inventory used by forward preflight with
     * the finite graph-cache optimizer. Memory accounting, distributed
     * schedule publication, and execution therefore price and retain exactly
     * the same physical graph identities.
     *
     * @param configured_buckets User/default captured-prefill buckets.
     * @param resident_graph_rows Maximum rows admitted by the memory plan.
     * @param configured_floor Minimum economical raw-prompt bucket.
     * @param maximum_bucket_count Number of retained prefill identities.
     * @return Sorted retained raw-prompt ladder, or empty for invalid bounds.
     */
    std::vector<int> retainedRawPrefillGraphBucketLadder(
        const std::vector<int> &configured_buckets,
        int resident_graph_rows,
        int configured_floor,
        std::size_t maximum_bucket_count);

    /**
     * @brief Select the smallest bucket that can contain real_seq_len tokens.
     *
     * Returns a failed selection when the list is empty, the real length is
     * invalid, or the prompt is longer than the largest configured bucket.
     */
    PrefillBucketSelection selectPrefillGraphBucket(
        int real_seq_len,
        const std::vector<int> &bucket_sizes);

    /**
     * @brief Return a padded token vector sized to the selected bucket.
     *
     * The first real_seq_len entries are copied from tokens. Remaining entries
     * are filled with pad_token_id. Invalid arguments return an empty vector.
     */
    std::vector<int> padPrefillTokensToBucket(
        const int *tokens,
        int real_seq_len,
        int bucket_seq_len,
        int pad_token_id);

    /**
     * @brief Plan a prompt as one or more bucket-sized prefill chunks.
     *
     * Chunks are greedily sized by the largest configured bucket so long prompts
     * can be represented as repeated fixed-topology executions. The final chunk
     * uses the smallest bucket that can contain its remainder.
     */
    std::vector<PrefillChunkPlan> planPrefillChunks(
        int total_real_tokens,
        const std::vector<int> &bucket_sizes);

    /**
     * @brief Plan a real-token range using an explicit chunk scheduling policy.
     */
    PrefillChunkSchedule planPrefillChunkSchedule(
        const PrefillChunkSchedulerPolicy &policy);

    /**
     * @brief Check a planned schedule against the device-resident chunk cursor.
     * @param schedule Successful plan of @p policy.
     * @param policy The policy that produced it (its real range is the admitted request rows).
     * @return Empty when every chunk's live rows equal what the captured GPU
     *         chunk materializer derives on device, min(bucket, remaining
     *         request rows); otherwise a diagnostic naming the first chunk.
     * @details The GPU materializer advances from the device cache cursor and
     * knows only the bucket width and the request total. A chunk the host
     * planner shortened (so that an atomic image span does not straddle its
     * end) is therefore not representable: the device would consume rows past
     * the planned end and split the span. Such a request is rejected before any
     * admission or cursor advance, never executed as a split text prefill.
     */
    std::optional<std::string> devicePrefillCursorScheduleMismatch(
        const PrefillChunkSchedule &schedule,
        const PrefillChunkSchedulerPolicy &policy);

    /**
     * @brief Decide whether chunk-boundary maintenance may run after a chunk.
     */
    PrefillChunkMaintenanceDecision evaluatePrefillChunkMaintenance(
        const PrefillChunkPlan &chunk,
        const PrefillChunkMaintenanceState &state);

    /**
     * @brief Build absolute position IDs for one fixed-bucket prefill chunk.
     *
     * Real rows receive positions `[token_offset, token_offset + real_count)`.
     * Padding rows receive deterministic continuation positions so graph inputs
     * remain fully initialized; later execution gates decide whether padded rows
     * are safe for a model/backend.
     */
    std::vector<int> buildPrefillChunkPositionIds(
        int real_count,
        int bucket_seq_len,
        int token_offset,
        int batch_size = 1);

    /**
     * @brief Build host inputs for one bucketed prefill chunk.
     *
     * The source tokens point at the full original prompt. The chunk plan selects
     * a real-token slice by offset/count and pads it to the bucket length. This
     * is the pure data-preparation half of the future `runPrefillChunk()` path.
     */
    PrefillChunkExecutionInput buildPrefillChunkExecutionInput(
        const int *tokens,
        int total_real_tokens,
        const PrefillChunkPlan &chunk,
        int pad_token_id,
        int batch_size = 1);

} // namespace llaminar2
