/**
 * @file PrefillGraphCache.h
 * @brief Participant-local ownership of retained prefill graph executables.
 *
 * ForwardExecutionEngine uses the typed entry lifecycle to prepare, capture
 * and replay an exact graph identity. Request reset changes live inputs while
 * preserving reusable topology; retirement must respect outstanding graph
 * submissions. Bucket admission shares the canonical serving floor with
 * runtime selection, so a short supported tail neither becomes eager work nor
 * silently pads to a larger historical capture threshold.
 */

#pragma once

#include "../../../backends/IGPUGraphCapture.h"
#include "../../../backends/IWorkerGPUContext.h"
#include "../../../backends/DeviceId.h"
#include "../graph/ComputeGraph.h"
#include "../graph/GraphCaptureGuard.h"
#include "../graph/StageTimeline.h"
#include "../../compute_stages/IComputeStage.h"
#include "utils/PrefillGraphBucketDefaults.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llaminar2
{

    /// Key identifying a unique prefill graph cache entry.
    /// Future-proofed for Tier 2 (domain/epoch fields present but defaulted).
    struct PrefillGraphCacheKey
    {
        int seq_len = 0;                      ///< Bucket/actual seq_len
        DeviceId device_id = DeviceId::cpu(); ///< Target device
        std::string domain_id = "single";     ///< Routed-expert rebalance domain (Tier 1: always "single")
        int participant_id = 0;               ///< Domain-local participant id for segmented routed-expert caches
        int real_token_count = 0;             ///< Real tokens represented inside a padded bucket (0 means exact/unspecified)
        int first_layer = 0;                  ///< First layer covered by this segment cache key
        int layer_count = 0;                  ///< Number of layers covered by this segment (0 means whole graph/unspecified)
        uint64_t placement_epoch = 0;         ///< Expert placement epoch (Tier 1: always 0)
        uint64_t topology_signature = 0;      ///< Hash of stage topology (Tier 1: 0)

        bool operator==(const PrefillGraphCacheKey &other) const;
    };

    struct PrefillGraphCacheKeyHash
    {
        size_t operator()(const PrefillGraphCacheKey &k) const;
    };

    /// Phase of the prefill graph cache state machine.
    enum class PrefillGraphPhase
    {
        Disabled,    ///< Feature disabled or unsupported config
        Cold,        ///< No reusable graph or lazy-initialization state for this key
        Initialized, ///< Lazy stage/kernel resources are initialized; current request is not armed
        Warmup,      ///< Current-request warmup complete, armed for capture on next run
        Capturing,   ///< Capture run in progress (stream recording)
        Ready        ///< Graph instantiated, ready for replay
    };

    /**
     * @brief Submission lifecycle of one instantiated prefill executable.
     *
     * Capture and instantiation do not execute kernels. The first subsequent
     * launch is transaction zero and must be distinguishable from steady
     * replay so setup can seal graphs without pretending inference occurred.
     */
    enum class PrefillGraphExecutableSubmissionState
    {
        Empty,                  ///< No complete executable is owned.
        MaterializedUnlaunched, ///< Instantiated executable awaits transaction zero.
        ReplayReady,            ///< At least one successful launch completed.
    };

    /// Controls how preflight treats padded-bucket stages that warm lazily.
    enum class PrefillGraphPreflightMode
    {
        Default,           ///< Cold padded buckets may use support-only checks; other states require readiness
        ColdPaddedSupport, ///< Validate padded-bucket support without requiring warmed capture readiness
        CaptureReady       ///< Require strict capture readiness for every stage
    };

    /**
     * @brief Declares whether active MoE placement is immutable for this graph.
     *
     * This is deliberately a scoped type rather than a Boolean.  It precedes
     * optional diagnostic pointers in `preflight()`, so a caller cannot
     * accidentally bind a pointer to a newly inserted Boolean policy slot.
     */
    enum class PrefillMoEGraphStability : uint8_t
    {
        Unstable, ///< Placement may change and padded capture must be rejected.
        Stable    ///< Placement is graph-stable for the captured transaction.
    };

    /// Reasons a prefill graph capture can be rejected.
    enum class PrefillGraphRejectReason
    {
        None,
        FeatureDisabled,        ///< LLAMINAR_GPU_GRAPHS=0
        PaddedBucketBelowMinimum, ///< Padded physical bucket is below the configured coalescing floor
        NotGPUDevice,           ///< CPU device
        SnapshotsActive,        ///< Obsolete: snapshots are post-graph diagnostics.
        ActiveMoERebalancing,   ///< Non-graph-stable dynamic MoE rebalance is active for a padded bucket
        CollectiveNodesPresent, ///< Graph has TP/PP collective stages
        StageNotCapturable,     ///< One or more stages return isGraphCapturable()=false
        GDNWithPaddedBucket,    ///< GDN/short-conv state would advance through padding rows
        HostPolicyDisabled,     ///< Host-level graph contract is not proven for this execution mode
        NoGPUContext,           ///< GPU context unavailable
        InvalidatedByPlacement, ///< Expert placement mutation since last capture
        SessionReset,           ///< Legacy name for request/session reset invalidation
        RequestStateReset       ///< Request/session reset invalidated captured live-state mutation
    };

    /// Convert PrefillGraphRejectReason to string for logging.
    const char *toString(PrefillGraphRejectReason reason);

    /// Configuration for prefill graph cache behavior.
    struct PrefillGraphConfig
    {
        bool enabled = true;                 ///< LLAMINAR_GPU_GRAPHS master flag
        int minimum_padded_bucket_seq_len = kDefaultPrefillGraphMinBucketSize; ///< Canonical serving floor; exact smaller graphs remain capturable.
        bool trace = false;                  ///< LLAMINAR_PREFILL_GRAPH_TRACE
        bool buckets_enabled = true;         ///< Bucketed capture is on by default; LLAMINAR_PREFILL_GRAPH_BUCKETS=0 opts out.
        std::vector<int> bucket_sizes;       ///< LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES
        size_t max_cached_entries =
            kDefaultPrefillGraphMaxCachedEntries; ///< LLAMINAR_PREFILL_GRAPH_MAX_BUCKETS
    };

    /// Per-entry state in the prefill graph cache.
    struct PrefillGraphEntry
    {
        PrefillGraphCacheKey key;
        PrefillGraphPhase phase = PrefillGraphPhase::Cold;
        /// Retained diagnostic per-stage timing events recorded into `capture` (declared first so `capture` retires first).
        std::unique_ptr<StageTimeline> captured_stage_timeline;
        std::unique_ptr<IGPUGraphCapture> capture; ///< GPU graph object
        size_t node_count = 0;                     ///< Nodes in captured graph
        uint64_t capture_timestamp_ns = 0;         ///< When capture completed
        int replay_count = 0;                      ///< Number of successful replays
        uint64_t last_access_tick = 0;             ///< Monotonic LRU timestamp
        PrefillGraphExecutableSubmissionState submission_state =
            PrefillGraphExecutableSubmissionState::Empty; ///< Exact executable launch lifecycle.
    };

    /// Lifetime counters for a bucket key, retained even if the graph entry is evicted.
    struct PrefillGraphLifecycleStats
    {
        uint64_t warmup_count = 0;      ///< Number of times this key entered Warmup.
        uint64_t initialized_count = 0; ///< Number of times request reset preserved lazy init only.
        uint64_t capture_count = 0;     ///< Number of successful captures for this key.
    };

    /// Summary of request-boundary prefill graph-cache cleanup.
    struct PrefillGraphRequestResetSummary
    {
        size_t ready_preserved = 0; ///< Ready executable entries retained for replay.
        size_t ready_demoted = 0; ///< Ready executable entries demoted to lazy-initialized state.
        size_t initialized = 0;   ///< Warmup/Initialized entries kept without request capture arming.
        size_t dropped = 0;       ///< Capturing/invalid entries dropped to Cold.
    };

    class PrefillGraphCache
    {
    public:
        explicit PrefillGraphCache(PrefillGraphConfig config);

        /// Get the current phase for a cache key.
        PrefillGraphPhase phase(const PrefillGraphCacheKey &key) const;

        /// Check if a ready graph exists for the given key.
        bool hasGraph(const PrefillGraphCacheKey &key) const;

        /// Run preflight checks to determine if a graph is eligible for capture.
        /// Returns None on success, or a specific reject reason.
        PrefillGraphRejectReason preflight(
            const ComputeGraph &graph,
            const PrefillGraphCacheKey &key,
            const std::unordered_set<std::string> *collective_nodes,
            bool snapshots_active,
            bool moe_rebalancing_active = false,
            int real_seq_len = 0,
            int bucket_seq_len = 0,
            PrefillGraphPreflightMode mode = PrefillGraphPreflightMode::Default,
            bool collectives_graph_capturable = false,
            bool heterogeneous_segmentation_admitted = false,
            PrefillMoEGraphStability moe_graph_stability =
                PrefillMoEGraphStability::Unstable,
            std::string *reject_stage_name = nullptr,
            std::string *reject_stage_type = nullptr) const;

        /// Mark warmup complete for a key. Transitions Cold → Warmup (arms capture).
        void markWarmedUp(const PrefillGraphCacheKey &key);

        /**
         * @brief Arm a cold entry for setup-only capture without eager inference.
         *
         * Serving-family setup has already allocated persistent graph storage
         * and prepared immutable launch descriptors. It therefore transitions
         * Cold directly to Initialized rather than executing a synthetic model
         * request merely to enter Warmup.
         *
         * Repeating the call for an Initialized entry is idempotent. Any other
         * state is a lifecycle violation because setup and request execution
         * would then have competing ownership.
         *
         * @param key Exact admitted physical prefill bucket identity.
         */
        void markInitializedForSetupMaterialization(
            const PrefillGraphCacheKey &key);

        /**
         * @brief Record and instantiate one prefill graph as an indivisible transaction.
         *
         * Warmup entries are armed by a fresh request-local warmup. Initialized
         * entries are accepted only after the caller has run strict capture-ready
         * preflight and prepared current request metadata. The supplied callback
         * records the graph body between one backend `beginCapture()` and its
         * matching `endCapture()`.
         *
         * The begin/body/end sequence is deliberately owned by this method.
         * Callers cannot leave a native CUDA/HIP stream in capture mode by
         * returning early, forgetting an abort call, or throwing from the graph
         * body. `ScopedBackendGraphCapture` closes every successfully opened
         * interval. A backend failure to leave native capture mode terminates the
         * process because stream ownership is unknowable after that point.
         *
         * @param key Capture-cache identity prepared by warmup or request reset.
         * @param gpu_ctx Worker context that owns the explicit native stream.
         * @param stream Exact stream on which every graph-body launch is recorded.
         * @param record_graph_body Callback that records all graph work and
         *        returns true only when every required launch was accepted.
         * @param dependency_ledger Optional frozen arena dependency plan. The
         *        production prefill executor always supplies one; controller unit
         *        tests without tensors may omit it.
         * @param expected_cuda_arrival_sites Original declared live-update sites; ordinary graphs declare zero.
         * @param model_layer_count Optional distinct transformer/MTP layer count covered by the
         *        captured graph (falls back to `key.layer_count` when zero).
         * @param enforce_per_layer_compute_node_budget Enforce Layer-2 `min(1024, 32 + 8*L)`
         *        per-layer budget in addition to the unconditional Layer-1 `<= 1024` ceiling.
         * @return true only when recording, capture closure, and graph
         *         instantiation all succeed. A false body result leaves the entry
         *         Cold and is never retried through eager execution.
         */
        bool captureAndInstantiate(
            const PrefillGraphCacheKey &key,
            IWorkerGPUContext *gpu_ctx,
            void *stream,
            const std::function<bool()> &record_graph_body,
            GraphCaptureDependencyLedger *dependency_ledger = nullptr,
            std::unique_ptr<StageTimeline> captured_stage_timeline = nullptr,
            std::size_t expected_cuda_arrival_sites = 0u,
            std::size_t model_layer_count = 0u,
            bool enforce_per_layer_compute_node_budget = true);

        /// Return retained diagnostic captured-graph stage timeline for a ready entry, or nullptr.
        StageTimeline *capturedStageTimeline(const PrefillGraphCacheKey &key);

        /// Launch (replay) the cached graph.
        /// Returns false if not Ready or launch fails.
        bool launch(const PrefillGraphCacheKey &key);

        /// Invalidate all cached entries (e.g., after expert placement mutation).
        void invalidateAll(PrefillGraphRejectReason reason = PrefillGraphRejectReason::InvalidatedByPlacement);

        /**
         * @brief Apply a typed request-boundary policy to prefill executables.
         *
         * `clear_cache()` resets live KV/GDN/short-conv contents without changing
         * their persistent device addresses. A complete Ready graph whose stages
         * consume those stable addresses can therefore survive the reset: fresh
         * request inputs and mutable replay metadata are published before its next
         * launch, while the executable continues to describe the same ownership
         * graph.
         *
         * Set @p preserve_ready_executables only for the replay-preserving reset
         * path. Hard resets leave it false and demote Ready entries to
         * Initialized. Warmup entries are always request-armed rather than
         * reusable captures, so they become Initialized and must pass strict
         * capture-readiness preflight before a later capture. Cold or invalid
         * entries are dropped.
         *
         * @param preserve_ready_executables Keep complete Ready executables bound
         *        to stable device storage. No partially captured entry is ever
         *        preserved.
         * @return Summary of preserved, demoted, initialized, and dropped entries.
         */
        PrefillGraphRequestResetSummary prepareEntriesForRequestReset(
            bool preserve_ready_executables = false);

        /// Invalidate a specific entry.
        void invalidate(const PrefillGraphCacheKey &key);

        /// Get the config.
        const PrefillGraphConfig &config() const { return config_; }

        /// Get number of cached entries.
        size_t size() const;

        /// Get node count for a ready entry (0 if not ready).
        size_t nodeCount(const PrefillGraphCacheKey &key) const;

        /// Get replay count for an entry.
        int replayCount(const PrefillGraphCacheKey &key) const;

        /** @return Whether a sealed executable still awaits transaction zero. */
        bool materializedTransactionZeroPending(
            const PrefillGraphCacheKey &key) const;

        /// Get number of entries evicted due to the configured cache cap.
        uint64_t evictionCount() const { return eviction_count_; }

        /// Get lifetime warmup count for a key, including entries later evicted.
        uint64_t warmupCount(const PrefillGraphCacheKey &key) const;

        /// Get lifetime lazy-initialized count for a key, including entries later evicted.
        uint64_t initializedCount(const PrefillGraphCacheKey &key) const;

        /// Get lifetime successful capture count for a key, including recaptures.
        uint64_t captureCount(const PrefillGraphCacheKey &key) const;

        /// Get the most recent invalidation reason for diagnostics and regression tests.
        PrefillGraphRejectReason lastInvalidationReason() const { return last_invalidation_reason_; }

    private:
        void touchEntry(PrefillGraphEntry &entry);
        void enforceCapacity(const PrefillGraphCacheKey *exempt_key = nullptr);

        PrefillGraphConfig config_;
        std::unordered_map<PrefillGraphCacheKey, PrefillGraphEntry, PrefillGraphCacheKeyHash> entries_;
        std::unordered_map<PrefillGraphCacheKey, PrefillGraphLifecycleStats, PrefillGraphCacheKeyHash> lifecycle_stats_;
        PrefillGraphRejectReason last_invalidation_reason_ = PrefillGraphRejectReason::None;
        uint64_t access_counter_ = 0;
        uint64_t eviction_count_ = 0;
    };

} // namespace llaminar2
