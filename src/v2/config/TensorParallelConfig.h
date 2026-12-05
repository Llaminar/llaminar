/**
 * @file TensorParallelConfig.h
 * @brief Configuration for tensor parallelism across heterogeneous devices
 *
 * Supports both equal splits (backward compatible) and proportional splits
 * for heterogeneous GPU configurations (e.g., NVIDIA 73% + AMD 27%).
 *
 * Design:
 * - DeviceShardingAssignment: Per-device assignment of heads, FFN slices, vocab
 * - TensorParallelConfig: Container with factory methods for common patterns
 * CPU ranks may share one host DeviceId; rank identity selects their shards.
 * Explicit QueryInterval coverage retains original source bounds and permits
 * only the overlaps justified by actual Q consumers. Defaults remain legacy.
 *
 * Usage:
 *   // Equal split across 2 GPUs
 *   auto config = TensorParallelConfig::equalSplit(2, n_heads, n_kv_heads, d_ff, vocab);
 *
 *   // Proportional split: NVIDIA gets 73%, AMD gets 27%
 *   auto config = TensorParallelConfig::proportionalSplit(
 *       {DeviceId::cuda(0), DeviceId::rocm(0)},
 *       {0.73f, 0.27f},
 *       n_heads, n_kv_heads, d_ff, vocab);
 */

#pragma once

#include "backends/DeviceId.h"
#include "KVHeadCoverage.h"
#include "QueryHeadPartitionDeclaration.h"
#include <cstdint>
#include <vector>
#include <optional>
#include <stdexcept>
#include <string>
#include <cmath>

// Forward declaration for factory method
namespace llaminar2
{
    class ILocalTPContext;
}

namespace llaminar2
{

    /**
     * @brief How a dense TP participant receives request prompt-embedding (image) rows.
     *
     * Sealed once by rank admission from the explicit `--mmproj` request and
     * carried, identical on every member, by the retained assignment that both
     * the activation BOM and the graph consume. A vision-capable checkpoint
     * alone never selects publication: text-only TP keeps no image roots.
     */
    enum class PromptEmbeddingPeerPublication : std::uint8_t
    {
        None,            ///< Text-only participant: no image bank, map or collective.
        RootedBroadcast, ///< Rows produced once on participant 0 (the original continuation
                         ///< GPU) and broadcast over the native TP communicator into every
                         ///< member's admitted bank.
    };

    /**
     * @brief Per-device assignment for tensor parallelism
     *
     * Contains the slice of work assigned to a single device, including:
     * - Attention head ranges (Q heads and KV heads for GQA)
     * - FFN dimension slice (gate/up/down projections)
     * - Vocabulary slice (LM head)
     */
    struct DeviceShardingAssignment
    {
        DeviceId device;

        // Attention sharding
        int head_start = 0;    // First Q head index for this device
        int head_count = 0;    // Number of Q heads
        int kv_head_start = 0; // First KV head index
        int kv_head_count = 0; // Number of KV heads (for GQA)

        // FFN sharding
        int d_ff_start = 0; // Start index in FFN dimension
        int d_ff_count = 0; // FFN slice size
        // Present only when these coordinates were bound directly to the shared native source axis.
        std::optional<int> native_shared_ffn_width;

        // LM Head sharding
        int vocab_start = 0; // Start index in vocabulary
        int vocab_count = 0; // Vocab slice size

        // Work fraction (for display/logging)
        float work_fraction = 0.0f;

        // Rank in the device group (0, 1, 2, ...)
        int local_rank = 0;

        /// Sealed request-image publication of this participant (uniform across the group).
        PromptEmbeddingPeerPublication prompt_embedding_publication = PromptEmbeddingPeerPublication::None;

        /**
         * @param other Original device assignment used by a graph/admission identity.
         * @return Whether every immutable shard coordinate and policy value agrees.
         */
        bool operator==(const DeviceShardingAssignment &other) const = default;

        /**
         * @brief Check if this assignment is valid (non-empty)
         */
        bool isValid() const
        {
            return device.is_valid() && head_count > 0;
        }

        /**
         * @brief Get head end index (exclusive)
         */
        int headEnd() const { return head_start + head_count; }

        /**
         * @brief Get KV head end index (exclusive)
         */
        int kvHeadEnd() const { return kv_head_start + kv_head_count; }

        /**
         * @brief Get d_ff end index (exclusive)
         */
        int dFFEnd() const { return d_ff_start + d_ff_count; }

        /**
         * @brief Get vocab end index (exclusive)
         */
        int vocabEnd() const { return vocab_start + vocab_count; }

        /**
         * @brief String representation for logging
         */
        std::string toString() const;
    };

    /**
     * @brief Configuration for tensor parallelism across devices
     *
     * Supports both equal splits (backward compatible) and proportional splits
     * for heterogeneous GPU configurations.
     *
     * Key design decisions:
     * - Head counts are always integers (no fractional heads)
     * - FFN slice sizes are aligned to 32 for quantization block boundaries
     * - KV heads maintain the Q-head to KV-head ratio for GQA correctness
     * - Work fractions are normalized to sum to 1.0
     */
    class TensorParallelConfig
    {
    public:
        // =========================================================================
        // Constructors
        // =========================================================================

        TensorParallelConfig() = default;
        explicit TensorParallelConfig(std::vector<DeviceShardingAssignment> assignments);
        /**
         * @brief Authenticate authored consumer-minimal intervals against original source bounds.
         * @param assignments Actual participant intervals; order is retained for device ownership.
         * @param source Original global Q/KV declaration; a union maximum cannot supply it.
         * @param query_partition Optional original consumer alignment, authenticated before totals.
         * @throws std::invalid_argument For missing coverage, unjustified overlap or invalid geometry.
         */
        TensorParallelConfig(std::vector<DeviceShardingAssignment> assignments,
                             KVHeadCoverageDeclaration source,
                             std::optional<QueryHeadPartitionDeclaration> query_partition = std::nullopt);
        /**
         * @brief Authenticate an aligned query declaration while preserving legacy KV ownership.
         * @param assignments Canonical participant-indexed original intervals.
         * @param query_partition Complete immutable original consumer declaration.
         * @throws std::invalid_argument For cuts, holes, empty owners or stale participant identity.
         */
        TensorParallelConfig(std::vector<DeviceShardingAssignment> assignments,
                             QueryHeadPartitionDeclaration query_partition);

        // =========================================================================
        // Accessors
        // =========================================================================

        const std::vector<DeviceShardingAssignment> &assignments() const { return assignments_; }
        /**
         * @brief Preserve participant order and assign positive whole shared-FFN source blocks.
         * @param columns Complete original shared intermediate width.
         * @param group Common native Down K block width across the retained source family.
         * @return Same TP assignment with only its FFN intervals replaced.
         */
        [[nodiscard]] TensorParallelConfig withNativeSharedFFN(int columns, int group) const;
        /**
         * @brief Seal one request-image publication policy on every participant.
         * @param publication Policy admitted for the complete roster.
         * @return Same assignment with only the publication policy replaced.
         * @throws std::invalid_argument For RootedBroadcast on fewer than two participants.
         */
        [[nodiscard]] TensorParallelConfig withPromptEmbeddingPublication(
            PromptEmbeddingPeerPublication publication) const;
        /**
         * @return The group's uniform publication policy.
         * @throws std::logic_error When members disagree (a stale or partial seal).
         */
        [[nodiscard]] PromptEmbeddingPeerPublication promptEmbeddingPublication() const;
        /**
         * @brief Select a shard by an unambiguous storage-device identity.
         * @param device Exact storage address space to find.
         * @return The sole assignment naming that device.
         * @throws std::out_of_range When the device is absent.
         * @throws std::invalid_argument When multiple ranks share the device; use forRank.
         */
        const DeviceShardingAssignment &forDevice(DeviceId device) const;
        const DeviceShardingAssignment &forRank(int rank) const;
        int worldSize() const { return static_cast<int>(assignments_.size()); }
        bool isProportional() const { return is_proportional_; }
        /** @return Explicit consumer policy; old construction always remains Legacy. */
        KVHeadCoveragePolicy kvHeadCoveragePolicy() const noexcept
        { return kv_coverage_ ? KVHeadCoveragePolicy::QueryInterval : KVHeadCoveragePolicy::Legacy; }
        /** @return Immutable original bounds only when explicitly authenticated. */
        const std::optional<KVHeadCoverageDeclaration> &kvHeadCoverageDeclaration() const noexcept
        { return kv_coverage_; }

        /** @return Original consumer declaration, when explicitly supplied at canonical construction. */
        const std::optional<QueryHeadPartitionDeclaration> &queryHeadPartitionDeclaration() const noexcept
        { return query_partition_; }
        /** @return Existing non-GDN default1 or authenticated consumer-derived step. */
        int queryHeadGranularity() const noexcept { return query_partition_ ? query_partition_->granularity() : 1; }

        // =========================================================================
        // Totals (for validation)
        // =========================================================================

        int totalHeads() const { return total_heads_; }
        int totalKVHeads() const { return total_kv_heads_; }
        int totalDFF() const { return total_d_ff_; }
        int totalVocab() const { return total_vocab_; }

        // =========================================================================
        // Validation
        // =========================================================================

        bool validate() const;
        std::string validationError() const;

        // =========================================================================
        // Factory Methods
        // =========================================================================

        /**
         * @brief Create equal 1/N splits (backward compatible)
         *
         * Divides work equally among world_size ranks. If work doesn't divide
         * evenly, earlier ranks get the remainder.
         *
         * @param world_size Number of ranks/devices
         * @param n_heads Total number of Q attention heads
         * @param n_kv_heads Total number of KV heads (for GQA)
         * @param d_ff FFN intermediate dimension
         * @param vocab_size Vocabulary size
         * @param devices Optional device IDs (defaults to cuda(0), cuda(1), ...)
         * @param kv_coverage Explicit consumer coverage opt-in; existing full-bank/disjoint defaults remain unchanged.
         * @param query_partition Original retained consumer declaration; absent retains query alignment1.
         * @return TensorParallelConfig with equal splits
         */
        static TensorParallelConfig equalSplit(
            int world_size,
            int n_heads,
            int n_kv_heads,
            int d_ff,
            int vocab_size,
            std::optional<std::vector<DeviceId>> devices = std::nullopt,
            KVHeadCoveragePolicy kv_coverage = KVHeadCoveragePolicy::Legacy,
            std::optional<QueryHeadPartitionDeclaration> query_partition = std::nullopt);

        /**
         * @brief Create proportional splits based on work fractions
         *
         * Assigns work to each device based on its work fraction. Useful for
         * heterogeneous configurations (e.g., fast GPU gets more work).
         *
         * Key behaviors:
         * - Work fractions are normalized to sum to 1.0
         * - Head counts are rounded to maintain integer heads
         * - KV heads maintain the Q-to-KV ratio for GQA
         * - FFN slices are aligned to 32-element boundaries
         *
         * @param devices Devices to distribute work across
         * @param work_fractions Relative work fraction per device (normalized)
         * @param kv_coverage Explicit consumer coverage opt-in; existing full-bank/disjoint defaults remain unchanged.
         * @param query_partition Original retained consumer declaration; absent retains query alignment1.
         * @param n_heads Total number of Q attention heads
         * @param n_kv_heads Total number of KV heads (for GQA)
         * @param d_ff FFN intermediate dimension
         * @param vocab_size Vocabulary size
         * @return TensorParallelConfig with proportional splits
         *
         * @throws std::invalid_argument if devices.size() != work_fractions.size()
         * @throws std::invalid_argument if any work fraction is negative
         */
        static TensorParallelConfig proportionalSplit(
            const std::vector<DeviceId> &devices,
            const std::vector<float> &work_fractions,
            int n_heads,
            int n_kv_heads,
            int d_ff,
            int vocab_size,
            KVHeadCoveragePolicy kv_coverage = KVHeadCoveragePolicy::Legacy,
            std::optional<QueryHeadPartitionDeclaration> query_partition = std::nullopt);

        /**
         * @brief Create single-device configuration (no parallelism)
         *
         * @param device The single device to use
         * @param n_heads Total number of Q attention heads
         * @param n_kv_heads Total number of KV heads
         * @param d_ff FFN intermediate dimension
         * @param vocab_size Vocabulary size
         * @return TensorParallelConfig for single device
         */
        static TensorParallelConfig singleDevice(
            DeviceId device,
            int n_heads,
            int n_kv_heads,
            int d_ff,
            int vocab_size);

        /**
         * @brief Create TensorParallelConfig from LOCAL TP context
         *
         * Converts ILocalTPContext device/weight info into DeviceShardingAssignments
         * for use by WeightManager during weight loading.
         *
         * @param local_tp_ctx LOCAL TP context with devices and weights
         * @param kv_coverage Explicit consumer coverage opt-in; existing full-bank/disjoint defaults remain unchanged.
         * @param query_partition Original retained consumer declaration; absent retains query alignment1.
         * @param n_heads Total Q attention heads
         * @param n_kv_heads Total KV heads (for GQA)
         * @param d_ff FFN intermediate dimension
         * @param vocab_size Vocabulary size
         * @return TensorParallelConfig with one assignment per device
         */
        static TensorParallelConfig fromLocalTPContext(
            const ILocalTPContext &local_tp_ctx,
            int n_heads,
            int n_kv_heads,
            int d_ff,
            int vocab_size,
            KVHeadCoveragePolicy kv_coverage = KVHeadCoveragePolicy::Legacy,
            std::optional<QueryHeadPartitionDeclaration> query_partition = std::nullopt);

        /**
         * @brief String representation for logging
         */
        std::string toString() const;

    private:
        std::vector<DeviceShardingAssignment> assignments_;
        int total_heads_ = 0;
        int total_kv_heads_ = 0;
        int total_d_ff_ = 0;
        int total_vocab_ = 0;
        bool is_proportional_ = false;
        std::optional<KVHeadCoverageDeclaration> kv_coverage_; ///< Original bounds; never inferred from replicas.
        std::optional<QueryHeadPartitionDeclaration> query_partition_; ///< Complete original consumer alignment, not another assignment.

        /** @brief Count logical original heads once; physical copies remain per-assignment BOM inputs. */
        void computeTotals();
        /** @return Precise source/coverage failure for explicit QueryInterval assignments, or empty. */
        std::string kvCoverageError() const;
        /** @return Source-bound query alignment/membership/extent failure, or empty. */
        std::string queryPartitionError() const;

        /**
         * @brief Round value to alignment boundary (round down)
         *
         * Used for FFN slices to maintain quantization block alignment.
         */
        static int roundToAlignment(int value, int alignment);

        /**
         * @brief Distribute integer count among N buckets proportionally
         *
         * Ensures sum equals total, handles rounding without losing elements.
         *
         * @param total Total count to distribute
         * @param fractions Normalized fractions (sum to 1.0)
         * @param alignment Alignment constraint (1 for heads, 32 for FFN)
         * @return Vector of counts, one per bucket
         */
        static std::vector<int> distributeProportionally(
            int total,
            const std::vector<float> &fractions,
            int alignment = 1);
    };

} // namespace llaminar2
