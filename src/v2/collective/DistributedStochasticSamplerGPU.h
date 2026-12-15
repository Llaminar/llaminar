/**
 * @file DistributedStochasticSamplerGPU.h
 * @brief Captured CUDA & ROCm Zero-AllGather distributed stochastic sampling & MTP rejection launchers (Wave-3 H-5).
 *
 * All launchers operate directly on shard-local `[rows, local_vocabulary]` FP32 logits
 * using the already-admitted `PeerPushBinding` resources (`exportPeerPushBinding`),
 * eliminating the `47.68 MB` TP4 `M=16` full-vocabulary AllGather across:
 *   1. `DistributedTopKTopPDistributionsF32`: shard-local penalized top-k -> `8k B/rank/row`
 *      PeerPush merge -> bit-exact `[rows, top_k]` `(target_token_ids, target_probs)` tables.
 *   2. `DistributedFullSupportSampleF32`: full-support (`top_k <= 0`) `temperature > 0`,
 *      exact 2-phase shifted-log `min_p`, and exact `top_p` in `<= 8` 16-way adaptive
 *      narrowing rounds over commutative `2^-44` fixed-point lattice weights + exact
 *      contiguous boundary tie split + canonical global-ID CDF draw.
 *   3. `DistributedStochasticMTPRejectF32`: aligned target/draft (or one-hot draft)
 *      distributed rejection with compact `12 B/rank/row` (FP32) / `24 B/rank/row` (FP64)
 *      acceptance check, optional Track 11/14B partition-enclosure early-exit certificate,
 *      and Zero-AllGather sharded residual `(p_v - q_v)_+` resampling on rejection.
 *
 * Every launch is graph-capture safe on one exact non-null stream with zero host syncs,
 * zero dynamic allocations, device-counted live rows, and `0B` register spills on
 * `sm_86`, `gfx906`, and `gfx1100`.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "kernels/common/SamplingMath.h"

#include <climits>
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    /** @brief Optional device-resident speculative penalty history binding for shard-local sampling. */
    struct DistributedGPUPenaltyHistory
    {
        const std::int32_t *generated_token_counts_device = nullptr;
        const void *penalty_policy_device = nullptr; ///< `const MTPGreedyPenaltyPolicy *`
        const std::int32_t *verifier_input_tokens_device = nullptr;

        [[nodiscard]] bool enabled() const noexcept
        {
            return generated_token_counts_device != nullptr && penalty_policy_device != nullptr;
        }
    };

    /** @brief Optional per-row device-resident Track 11/14B partition enclosure `[Z_lo, Z_hi]` for early accept. */
    struct alignas(8) DistributedGPUPartitionEnclosureRow
    {
        double opened_mass = 0.0;
        double z_lo = 0.0;
        double z_hi = 0.0;
        double draft_unnorm_p = 0.0;
        double draft_q = 0.0;
        std::int32_t valid = 0;
        std::int32_t reserved = 0;
    };

    /** @brief Launch parameters for captured Zero-AllGather shard-local top-k/top-p/min-p distribution construction. */
    struct DistributedTopKTopPParams
    {
        PeerPushBinding peer_push{};
        const float *local_logits_device = nullptr;
        int row_count = 0;
        int local_vocab = 0;
        int logits_row_stride = 0;
        int vocab_offset = 0;
        const std::int32_t *active_rows_device = nullptr;

        int top_k = 0; ///< Must be in `[1, sampling_math::kMaxTopK]`.
        float top_p = 1.0f;
        float min_p = 0.0f;
        float temperature = 1.0f;

        DistributedGPUPenaltyHistory penalty_history{};

        std::int32_t *out_token_ids_device = nullptr;
        float *out_probs_device = nullptr;
        int output_row_stride = 0;

        unsigned long long *payload_bytes_device = nullptr;
        int device_ordinal = -1;
        void *stream = nullptr;
    };

    /** @brief Launch parameters for captured Zero-AllGather full-support (`top_k <= 0`) distributed sampling. */
    struct DistributedFullSupportSampleParams
    {
        PeerPushBinding peer_push{};
        const float *local_logits_device = nullptr;
        int row_count = 0;
        int local_vocab = 0;
        int logits_row_stride = 0;
        int vocab_offset = 0;
        const std::int32_t *active_rows_device = nullptr;

        float temperature = 1.0f;
        float min_p = 0.0f;
        float top_p = 1.0f;

        DistributedGPUPenaltyHistory penalty_history{};

        const float *thresholds_device = nullptr; ///< `[row_count]` uniform draws in `[0, 1)`.
        std::int32_t *out_tokens_device = nullptr;
        std::uint32_t *out_cutoff_keys_device = nullptr; ///< Optional `[row_count]` nucleus cutoff keys.

        unsigned long long *payload_bytes_device = nullptr;
        int device_ordinal = -1;
        void *stream = nullptr;
    };

    /** @brief Launch parameters for captured Zero-AllGather distributed stochastic MTP rejection. */
    struct DistributedStochasticMTPRejectParams
    {
        PeerPushBinding peer_push{};
        const float *target_local_logits_device = nullptr;
        const float *draft_local_logits_device = nullptr; ///< Optional; null selects one-hot draft `q(y) = 1`.
        int row_count = 0;
        int local_vocab = 0;
        int target_row_stride = 0;
        int draft_row_stride = 0;
        int vocab_offset = 0;
        const std::int32_t *active_rows_device = nullptr;

        float temperature = 1.0f;
        float min_p = 0.0f;

        DistributedGPUPenaltyHistory penalty_history{};

        const std::int32_t *draft_tokens_device = nullptr;       ///< `[row_count]` proposed global draft token IDs.
        const float *accept_thresholds_device = nullptr;         ///< `[row_count]` uniform accept draws in `[0, 1)`.
        const float *residual_thresholds_device = nullptr;       ///< `[row_count]` uniform residual draws in `[0, 1)`.
        const DistributedGPUPartitionEnclosureRow *enclosures_device = nullptr; ///< Optional Track 11/14B early-exit enclosures.

        std::int32_t *out_tokens_device = nullptr;   ///< `[row_count]` accepted draft or residual recovered global token ID.
        std::int32_t *out_accepted_device = nullptr; ///< `[row_count]` 1 if accepted, 0 if rejected.

        unsigned long long *payload_bytes_device = nullptr;
        int device_ordinal = -1;
        void *stream = nullptr;
    };

    /** @brief Check basic PeerPush binding readiness for per-row distributed stochastic sampling kernels. */
    [[nodiscard]] inline bool canUseDistributedStochasticPeerPush(
        const PeerPushBinding &binding,
        int row_count,
        bool is_rocm) noexcept
    {
        if (!binding.endpoints || !binding.abort ||
            binding.layout.participants < 2 ||
            binding.rank < 0 || binding.rank >= binding.layout.participants ||
            row_count <= 0 ||
            static_cast<std::size_t>(row_count) > binding.layout.blocks ||
            binding.layout.blocks == 0u ||
            binding.layout.bank_elements / PeerPushLayout::elements_per_block != binding.layout.blocks)
        {
            return false;
        }
        if (is_rocm)
        {
            const std::size_t P = static_cast<std::size_t>(binding.layout.participants);
            const std::size_t pm1 = P - 1u;
            if (P * binding.layout.bank_elements <
                pm1 * static_cast<std::size_t>(row_count) * PeerPushLayout::elements_per_block)
            {
                return false;
            }
        }
        return true;
    }

    bool launchCUDADistributedTopKTopPDistributionsF32(const DistributedTopKTopPParams &params);
    bool launchROCmDistributedTopKTopPDistributionsF32(const DistributedTopKTopPParams &params);

    bool launchCUDADistributedFullSupportSampleF32(const DistributedFullSupportSampleParams &params);
    bool launchROCmDistributedFullSupportSampleF32(const DistributedFullSupportSampleParams &params);

    bool launchCUDADistributedStochasticMTPRejectF32(const DistributedStochasticMTPRejectParams &params);
    bool launchROCmDistributedStochasticMTPRejectF32(const DistributedStochasticMTPRejectParams &params);
} // namespace llaminar2
