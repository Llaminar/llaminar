/**
 * @file DistributedStochasticSampler.h
 * @brief Zero-AllGather exact distributed vocabulary sampling & stochastic MTP rejection (Wave-3 H-5 / Track 14A + 11/14B).
 *
 * Implements the formally verified Track 14A and Track 11/14B distributed vocabulary
 * protocols so tensor-parallel shards keep logits, penalties, filters, and rejection
 * residuals local through token selection without ever gathering full FP32 vocabulary rows:
 *   - Greedy argmax: 8 B/rank/row (`(score, -global_id)` lexicographic max).
 *   - Exact top-k: `8 * min(k, local_n)` B/rank/row with explicit offsets & short-shard safety.
 *   - Exact temperature + 2-phase `min_p`: `16 B/rank/row` online-softmax merge + shifted
 *     FP64 log-cutoff (`x_v - m >= log(min_p)`, avoiding FP32 `m + log(min_p)` boundary bugs).
 *   - Exact full-support nucleus `top_p` (`top_k == 0`): ordered-FP32 key bijection +
 *     exact commutative `uint64_t` fixed-point exponential lattice (`Q = 2^44`, eliminating
 *     FP32 tree-order drift) + `<= 32` binary probes or `<= 8` 16-way adaptive narrowing
 *     rounds + exact boundary tie split (contiguous ID-ordered shards in 0 extra rounds,
 *     interleaved shards via exact global-ID search).
 *   - Exact distributed stochastic MTP rejection: `12 B/rank/row` accept record
 *     (`(max_logit, shifted_exp_sum, owned_draft_logit)`) + zero-AllGather sharded residual
 *     resampling `(p_v - q_v)_+` on rejection (`0-ULP` target law `min(p, q) + (p - q)_+ = p`).
 *   - Track 11 / 14B partition-function enclosure (`[Z_lo, Z_hi]`) certificates for
 *     opened-group early exit, fixed-CDF token certification, and partition-bounded rejection.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    /** @brief Exact commutative fixed-point fractional precision for normalized exp weights (`Q = 2^44`). */
    inline constexpr unsigned kDistributedExpLatticeShift = 44u;
    inline constexpr std::uint64_t kDistributedExpLatticeUnit = 1ULL << kDistributedExpLatticeShift;

    /**
     * @brief Strictly order-preserving bijection from finite IEEE-754 FP32 to `uint32_t`.
     *
     * Canonicalizes `-0.0f` to `+0.0f` before mapping so negative and positive zero share
     * one canonical key and never split a tie group.
     */
    [[nodiscard]] inline std::uint32_t fp32ToOrderedKey(float value) noexcept
    {
        if (value == 0.0f)
            value = 0.0f;
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    }

    /** @brief Exact inverse of `fp32ToOrderedKey` for finite IEEE-754 FP32 values. */
    [[nodiscard]] inline float orderedKeyToFp32(std::uint32_t key) noexcept
    {
        const std::uint32_t bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    /**
     * @brief Quantize a normalized exponential weight `w in [0, 1]` onto the exact `2^-44` lattice.
     *
     * Summing quantized weights across shards, GPU blocks, or reduction trees is exact,
     * associative, and commutative for vocabularies up to `524,288` in `uint64_t` (and
     * unbounded in `unsigned __int128`), eliminating FP32 tree-order sensitivity in top-p.
     */
    [[nodiscard]] inline std::uint64_t quantizeNormalizedExpWeight(double w) noexcept
    {
        if (!(w > 0.0) || !std::isfinite(w))
            return 0ULL;
        if (w >= 1.0)
            return kDistributedExpLatticeUnit;
        const double scaled = w * static_cast<double>(kDistributedExpLatticeUnit);
        const auto rounded = static_cast<std::uint64_t>(std::nearbyint(scaled));
        return rounded > kDistributedExpLatticeUnit ? kDistributedExpLatticeUnit : rounded;
    }

    /** @brief Token-local repetition, frequency, and presence penalty context (commutes with sharding). */
    struct DistributedPenaltySpec
    {
        float repetition_penalty = 1.0f;
        float frequency_penalty = 0.0f;
        float presence_penalty = 0.0f;
        const std::int32_t *durable_token_counts = nullptr;
        int durable_token_counts_size = 0;
        const std::int32_t *speculative_prefix_tokens = nullptr;
        int speculative_prefix_length = 0;

        [[nodiscard]] bool enabled() const noexcept
        {
            return (repetition_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f) &&
                   ((durable_token_counts != nullptr && durable_token_counts_size > 0) ||
                    (speculative_prefix_tokens != nullptr && speculative_prefix_length > 0));
        }
    };

    /** @brief Apply token-local penalties using global token ID (commutes identically with vocabulary sharding). */
    [[nodiscard]] inline float applyDistributedTokenPenalty(
        float raw_logit,
        int global_token_id,
        const DistributedPenaltySpec &penalties) noexcept
    {
        if (!std::isfinite(raw_logit) || !penalties.enabled() || global_token_id < 0)
            return raw_logit;
        int count = 0;
        if (penalties.durable_token_counts && global_token_id < penalties.durable_token_counts_size)
        {
            const int c = penalties.durable_token_counts[global_token_id];
            if (c > 0)
                count += c;
        }
        if (penalties.speculative_prefix_tokens && penalties.speculative_prefix_length > 0)
        {
            for (int i = 0; i < penalties.speculative_prefix_length; ++i)
            {
                if (penalties.speculative_prefix_tokens[i] == global_token_id)
                    ++count;
            }
        }
        if (count <= 0)
            return raw_logit;
        float adjusted = raw_logit;
        if (penalties.repetition_penalty != 1.0f && penalties.repetition_penalty > 0.0f)
        {
            adjusted = (adjusted > 0.0f)
                           ? (adjusted / penalties.repetition_penalty)
                           : (adjusted * penalties.repetition_penalty);
        }
        adjusted -= penalties.frequency_penalty * static_cast<float>(count) + penalties.presence_penalty;
        return adjusted;
    }

    /** @brief Non-owning view of one vocabulary shard (contiguous offset or explicit interleaved global IDs). */
    struct DistributedLogitShardView
    {
        const float *logits = nullptr;
        int count = 0;
        int vocab_offset = 0;
        const std::int32_t *global_token_ids = nullptr; ///< Optional explicit global IDs for interleaved layouts.

        [[nodiscard]] int globalId(int local_index) const noexcept
        {
            return global_token_ids ? static_cast<int>(global_token_ids[local_index])
                                    : (vocab_offset + local_index);
        }
    };

    /** @brief Nucleus threshold search radix over ordered 32-bit FP32 keys. */
    enum class NucleusSearchRadix : std::uint8_t
    {
        Radix16,  ///< 16-way adaptive narrowing (`<= 8` rounds, exact 32-bit convergence).
        Binary32, ///< Classic 1-probe binary search (`<= 32` rounds, exact 32-bit convergence).
    };

    /** @brief Full-support distributed sampling parameters (supports arbitrary `top_k`, `top_p`, `min_p`). */
    struct DistributedSamplingConfig
    {
        float temperature = 1.0f;
        int top_k = 0;        ///< `<= 0` means full-vocabulary support (never clamped to 40).
        float top_p = 1.0f;   ///< `(0, 1]`; `< 1` triggers exact nucleus filtering.
        float min_p = 0.0f;   ///< `[0, 1]`; `> 0` triggers exact 2-phase shifted-log min-p filtering.
        NucleusSearchRadix nucleus_radix = NucleusSearchRadix::Radix16;
        DistributedPenaltySpec penalties{};
    };

    /** @brief Compact `8 B/rank/row` greedy candidate record. */
    struct DistributedGreedyCandidate
    {
        float score = -INFINITY;
        std::int32_t global_id = -1;
    };

    /** @brief Compact online-softmax shard summary (`(m_i, S_i)`). */
    struct DistributedSoftmaxShardSummary
    {
        double max_scaled = -INFINITY;
        double exp_sum = 0.0;
        std::uint32_t min_key = 0xFFFFFFFFu;
        std::uint32_t max_key = 0u;
        int active_count = 0;
    };

    /** @brief Compact `12 B/rank/row` FP32 acceptance record for distributed stochastic MTP rejection. */
    struct DistributedRejectionAcceptRecordFP32
    {
        float max_scaled = -INFINITY;
        float exp_sum = 0.0f;
        float owned_draft_scaled = -INFINITY;
    };
    static_assert(sizeof(DistributedRejectionAcceptRecordFP32) == 12u,
                  "Track 14A conditional acceptance record must be exactly 12 bytes/rank/row");

    /** @brief Result of one distributed sampling operation with exact protocol telemetry. */
    struct DistributedSampleResult
    {
        bool ok = false;
        std::string error;
        std::int32_t token_id = -1;
        std::uint32_t nucleus_cutoff_key = 0u;
        std::size_t kept_token_count = 0u;
        int score_probe_rounds = 0;
        int tie_id_probe_rounds = 0;
        std::size_t wire_bytes_per_rank = 0u;
    };

    /** @brief Result of one distributed stochastic MTP verification row (zero full-vocab AllGather). */
    struct DistributedRejectionResult
    {
        bool ok = false;
        std::string error;
        std::int32_t draft_token = -1;
        std::int32_t token_id = -1;
        bool accepted = false;
        bool used_residual_pass = false;
        bool certified_by_partition_enclosure = false;
        double target_prob_draft = 0.0;
        double draft_prob_draft = 0.0;
        double accept_probability = 0.0;
        double residual_total = 0.0;
        std::size_t wire_bytes_per_rank = 0u;
    };

    /** @brief One unopened block/cluster score enclosure for Track 11 / 14B partition bounds. */
    struct UnopenedScoreBlock
    {
        double lower_score = 0.0;
        double upper_score = 0.0;
        std::size_t count = 0u;
    };

    /** @brief Certified partition-function enclosure `Z_lo <= Z <= Z_hi` at positive temperature. */
    struct PartitionEnclosure
    {
        double opened_mass = 0.0;
        double z_lo = 0.0;
        double z_hi = 0.0;
        bool valid = false;
    };

    /** @brief Partition-bounded stochastic MTP rejection certificate decision. */
    enum class PartitionRejectionDecision : std::uint8_t
    {
        NeedsRefinement = 0,
        CertifyAccept = 1,
        CertifyReject = 2,
    };

    /** @brief Return true iff shards use implicit contiguous strictly ascending global ID ranges. */
    [[nodiscard]] bool areShardsContiguousIdOrdered(
        std::span<const DistributedLogitShardView> shards) noexcept;

    /** @brief Merge two associative online-softmax shard summaries (`online_softmax_merge`). */
    [[nodiscard]] DistributedSoftmaxShardSummary mergeOnlineSoftmaxSummary(
        const DistributedSoftmaxShardSummary &a,
        const DistributedSoftmaxShardSummary &b) noexcept;

    /**
     * @brief Exact distributed greedy selection (`8 B/rank/row`, tie broken by lowest global ID).
     */
    [[nodiscard]] DistributedSampleResult sampleDistributedGreedy(
        std::span<const DistributedLogitShardView> shards,
        const DistributedPenaltySpec &penalties = {});

    /**
     * @brief Exact distributed sampling across arbitrary disjoint shards (greedy, top-k, min-p, top-p).
     *
     * Handles:
     *  - `temperature <= 0` or `(top_k == 1 && top_p >= 1 && min_p <= 0)` -> exact greedy (`8 B/rank/row`).
     *  - `top_k >= 1` -> exact shard top-`min(k, n_i)` merge (`8 * min(k, n_i) B/rank/row`) + optional `min_p`/`top_p`.
     *  - `top_k <= 0` -> exact full-support distributed `temperature` + 2-phase `min_p` +
     *    `<= 8`-round 16-way (or `<= 32`-probe binary) exact `top_p` with boundary tie split.
     *
     * Guarantees `0-ULP` target-law equivalence to full-vocabulary sampling (and exact token
     * identity for contiguous ID-ordered shards under the same uniform `threshold in [0, 1)`).
     */
    [[nodiscard]] DistributedSampleResult sampleDistributed(
        std::span<const DistributedLogitShardView> shards,
        const DistributedSamplingConfig &config,
        float threshold);

    /**
     * @brief Exact Zero-AllGather distributed stochastic MTP rejection row (`12 B/rank/row` accept + sharded residual).
     *
     * Aligned target and draft shards keep all logits and filtered distributions local.
     * When `draft_shards` is empty (`no_draft_probabilities` / one-hot mode), `q(y) = 1`
     * and rejection resamples from `p` with `y` removed (`(p_v - 1_{v==y})_+`).
     * When `draft_shards` is provided, every shard must match `target_shards` in count and
     * global ID mapping; rejection computes exact `R_i = sum max(0, p_v - q_v)` per shard
     * (`8 B/rank/row`) and resamples without ever gathering full vocabulary logits.
     *
     * Optional `enclosure` + `draft_unnorm_p` + `draft_q` enable Track 11/14B partition-bounded
     * early accept/reject certification before scanning full shards.
     */
    [[nodiscard]] DistributedRejectionResult verifyDistributedStochasticMTPRow(
        std::span<const DistributedLogitShardView> target_shards,
        std::span<const DistributedLogitShardView> draft_shards,
        const DistributedSamplingConfig &config,
        std::int32_t draft_token,
        float accept_threshold,
        float residual_threshold,
        const PartitionEnclosure *optional_target_enclosure = nullptr,
        double optional_draft_unnorm_p = 0.0,
        double optional_draft_q = 0.0);

    /**
     * @brief Compute Track 11 / 14B certified partition enclosure `[Z_lo, Z_hi]` from opened mass and unopened score intervals.
     */
    [[nodiscard]] PartitionEnclosure computePartitionEnclosure(
        double opened_mass,
        double shift_m,
        double temperature,
        std::span<const UnopenedScoreBlock> unopened_blocks) noexcept;

    /**
     * @brief Track 14B `opened_group_early_exit`: true iff `u < A / Z_hi`, certifying draw lies in opened group.
     */
    [[nodiscard]] bool canCertifyOpenedGroupExit(
        double u,
        const PartitionEnclosure &enclosure) noexcept;

    /**
     * @brief Track 14B `fixed_cdf_token_certificate`: true iff `a <= u * Z_lo && u * Z_hi < b`, certifying fixed-CDF token.
     */
    [[nodiscard]] bool canCertifyFixedCdfToken(
        double u,
        double prefix_a,
        double prefix_b,
        const PartitionEnclosure &enclosure) noexcept;

    /**
     * @brief Track 11 / 14B partition-bounded stochastic MTP rejection certificate using `[Z_lo, Z_hi]`.
     */
    [[nodiscard]] PartitionRejectionDecision classifyPartitionBoundedRejection(
        double draft_unnorm_p,
        double draft_q,
        double accept_u,
        const PartitionEnclosure &enclosure) noexcept;
} // namespace llaminar2
