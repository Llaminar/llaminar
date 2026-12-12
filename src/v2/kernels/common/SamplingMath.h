/**
 * @file SamplingMath.h
 * @brief Shared CPU/CUDA/ROCm sampling and device-generation transitions.
 *
 * Request admission supplies immutable policy; the resident controller owns
 * budgets, response publication and completion thereafter. These host/device
 * helpers give both GPU compilers and device-free state-machine tests the same
 * arithmetic and lifecycle, without a second host ledger or backend-specific
 * interpretation of a sampled token.
 */
#pragma once
#include "MTPDepthTransactionTrace.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "DeviceGenerationInitialization.h"
#include "DeviceGenerationControlLayout.h"
#include "execution/config/MTPDepthDefaults.h"
#include "execution/mtp/MTPDepthLearnedPolicy.h"
#include "execution/mtp/MTPDepthCostProfile.h"
#include "execution/mtp/MTPDynamicPolicy2.h"
#include "execution/mtp/MTPReversibleProposalGate.h"
#include "execution/mtp/MTPSurvivalDepthSelector.h"
#include "execution/mtp/MTPShiftedCacheOrigin.h"
#include "utils/PrefillGraphBucketDefaults.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_SAMPLING_HD __host__ __device__ inline
#define LLAMINAR_DEPTH_CONTROL_HD __host__ __device__ __forceinline__
#else
#define LLAMINAR_SAMPLING_HD inline
#define LLAMINAR_DEPTH_CONTROL_HD inline
#endif

namespace llaminar2::sampling_math
{
    /**
     * @brief Apply the sign-aware repetition law before additive history penalties.
     * @param value Original logit of a token present in the live history.
     * @param repetition Positive finite request factor; one preserves neutral arithmetic.
     * @param additive Combined presence, frequency and optional DRY adjustment.
     * @return Adjusted logit; callers leave unseen tokens untouched.
     */
    LLAMINAR_SAMPLING_HD float penalizedLogit(float value, float repetition, float additive)
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        // Sampling is a probability law. Keep round-to-nearest division and a
        // distinct subtraction even when surrounding model kernels use fast math.
        if (repetition != 1.0f)
            value = value < 0.0f ? __fmul_rn(value, repetition) : __fdiv_rn(value, repetition);
        return __fsub_rn(value, additive);
#else
        if (repetition != 1.0f)
            value = value < 0.0f ? value * repetition : value / repetition;
        return value - additive;
#endif
    }

    /**
     * @brief Packed prompt membership plus generated frequency in one arena word.
     *
     * Repetition observes the complete prompt and output; OpenAI presence and
     * frequency observe output only. A reserved positive bit records immutable
     * prompt membership without a second vocabulary allocation or live ledger.
     * Generated counts occupy the lower 30 bits and retain the flag on increment.
     */
    struct TokenPenaltyHistory
    {
        static constexpr int32_t prompt_bit = int32_t{1} << 30;
        static constexpr int32_t count_mask = prompt_bit - 1;
        /** @return Generated frequency, excluding immutable prompt membership. */
        LLAMINAR_SAMPLING_HD static int generatedCount(int32_t encoded) { return encoded & count_mask; }
        /** @return Whether this token appeared in the admitted prompt. */
        LLAMINAR_SAMPLING_HD static bool inPrompt(int32_t encoded) { return (encoded & prompt_bit) != 0; }
        /** @return Whether increment preserves the count and membership fields. */
        LLAMINAR_SAMPLING_HD static bool canIncrement(int32_t encoded)
        { return encoded >= 0 && generatedCount(encoded) != count_mask; }
        /** @return Encoded history with prompt membership set, preserving frequency. */
        LLAMINAR_SAMPLING_HD static int32_t withPrompt(int32_t encoded) { return encoded | prompt_bit; }
    };

    constexpr int kMaxTopK = 256;

    /**
     * @brief Default number of draft-token comparisons in one MTP transaction.
     *
     * A target verifier evaluates one row per draft token plus a terminal bonus
     * row.  The shared grouped-verifier capacity therefore leaves exactly one
     * row for that bonus.  Kernels consume the runtime row count and do not
     * specialize on this value; it sizes the default graph-owned mailboxes and
     * value-owned launch parameters only.
     */
    constexpr int kSpeculativeBatchMaxRows =
        kDefaultNativeQuantisedVerifierRowCapacity - 1;
    constexpr int kSpeculativeBatchMaxOutputTokens =
        kSpeculativeBatchMaxRows + 1;
    constexpr int kSpeculativeBatchMaxStopTokens = 8;
    constexpr int kSpeculativeBatchMetaCount = 12;
    constexpr float kMaxUnitThreshold = 0.99999994f;
    constexpr uint64_t kInverseSampleDomain = 0xA0761D6478BD642FULL;
    constexpr uint64_t kMTPSpecDrawPurposesPerToken = 8;

    /**
     * @brief ABI version for the retained first-transaction MTP diagnostic.
     *
     * The record is copied byte-for-byte from device storage only after a
     * mirrored participant mismatch has already made inference fatal. Keeping
     * an explicit version in the payload prevents a stale host formatter from
     * silently interpreting a changed device layout.
     */
    constexpr uint32_t kMTPFirstTransactionDiagnosticVersion = 2;

    /** @brief ABI version for the last committed verifier transaction identity. */
    constexpr uint32_t kMTPCommittedVerifierIdentityVersion = 1;

    /**
     * @brief Authority-owned identity of the last response-visible MTP transaction.
     *
     * The verifier input row is reusable graph scratch: observing it after a
     * transaction does not prove that the row belongs to the transaction whose
     * response and controller counters became visible.  The response/state
     * commit operation copies the exact active `[target, drafts...]` prefix
     * into this record in the same request-owned lane that advances those
     * counters. GPU execution owns the record on device; CPU execution owns it
     * on the host. It writes @ref valid last, so an ordered diagnostic read
     * observes either no committed identity or one complete, versioned
     * transaction.
     *
     * This record is evidence only.  It is never read by sampling, controller,
     * KV, or response-publication code and therefore cannot become a host
     * shadow of device execution state.
     */
    struct alignas(8) MTPCommittedVerifierIdentityRecord
    {
        uint32_t valid = 0; ///< Written last after every other field is complete.
        uint32_t version = kMTPCommittedVerifierIdentityVersion;
        int32_t transaction_count = 0;
        int32_t draft_depth = 0;
        int32_t verifier_input_tokens[kSpeculativeBatchMaxOutputTokens] = {};
    };
    static_assert(
        sizeof(MTPCommittedVerifierIdentityRecord) % sizeof(int32_t) == 0,
        "The arena stores committed verifier identities as whole INT32 words");

    /**
     * @brief Materialize a committed verifier identity from explicit authority values.
     *
     * CPU publication has no device-generation controller row: its transaction
     * count and selected depth are host-owned values committed by the typed
     * speculative-state publisher. GPU publication obtains the same two values
     * from its device controller and delegates here. Keeping the byte layout and
     * validation in one host/device helper prevents the two ownership domains
     * from producing subtly different diagnostic evidence.
     *
     * @param verifier_input_tokens Exact request-local `[target, drafts...]` row.
     * @param verifier_input_token_stride Physical row capacity in INT32 words.
     * @param transaction_count Monotonic committed transaction ordinal.
     * @param draft_depth Number of speculative predictor tokens in the row.
     * @param record Authority-owned persistent identity destination.
     * @return true when a complete committed identity was published.
     */
    LLAMINAR_SAMPLING_HD bool materialize_committed_verifier_identity(
        const int32_t *verifier_input_tokens,
        int verifier_input_token_stride,
        int transaction_count,
        int draft_depth,
        MTPCommittedVerifierIdentityRecord *record)
    {
        if (!record || !verifier_input_tokens ||
            draft_depth <= 0 || draft_depth > kSpeculativeBatchMaxRows ||
            verifier_input_token_stride < draft_depth + 1 ||
            transaction_count <= 0)
        {
            return false;
        }
        for (int row = 0; row <= draft_depth; ++row)
        {
            if (verifier_input_tokens[row] < 0)
                return false;
        }

        record->valid = 0;
        record->version = kMTPCommittedVerifierIdentityVersion;
        record->transaction_count = transaction_count;
        record->draft_depth = draft_depth;
        for (int row = 0; row < kSpeculativeBatchMaxOutputTokens; ++row)
        {
            record->verifier_input_tokens[row] =
                row <= draft_depth ? verifier_input_tokens[row] : -1;
        }
        record->valid = 1;
        return true;
    }

    /**
     * @brief Ordered MTP-sidecar boundaries retained for transaction zero.
     *
     * The proposal graph reuses one activation workspace for every draft and
     * every device-controlled transaction.  A terminal failure therefore sees
     * only the last sidecar that happened to execute.  These stable boundary
     * identifiers let the captured draft-publication stage preserve a compact
     * digest immediately after each sidecar, before the shared workspace is
     * overwritten by the next proposal.
     */
    enum class MTPFirstTransactionDraftBoundary : int32_t
    {
        TerminalHiddenInput = 0,
        Embedding,
        NormalizedTerminalHidden,
        NormalizedEmbedding,
        ConcatenatedInput,
        ProjectedInput,
        AttentionQuery,
        AttentionKey,
        AttentionValue,
        AttentionOutput,
        AttentionProjection,
        MoEExpertIndices,
        MoEExpertWeights,
        MoERoutedOutput,
        MoESharedOutput,
        FFNOutput,
        FinalHidden,
        ScoredLogits,
        Count,
    };
    constexpr int kMTPFirstTransactionDraftBoundaryCount =
        static_cast<int>(MTPFirstTransactionDraftBoundary::Count);

    /**
     * @brief Device-resident evidence from the first stochastic MTP transaction.
     *
     * A device-controlled generation graph may execute several verifier
     * transactions before its single terminal host observation. Ordinary
     * scratch buffers therefore contain the final transaction, which is too
     * late to diagnose a participant divergence that happened in transaction
     * zero. The fused serial-equivalent outcome kernel optionally records this
     * fixed-size payload before publication advances the device controller.
     *
     * The payload deliberately retains hashes rather than complete Top-K rows.
     * Each hash covers the exact token-id and FP32 probability bits in canonical
     * scan order. Together with the seed, logical position, thresholds, sampled
     * tokens, verifier inputs, and compact result, this distinguishes four
     * boundaries without perturbing the production graph topology:
     *
     *  - unequal target-distribution hashes identify grouped-forward drift;
     *  - equal hashes with unequal thresholds identify RNG-position drift;
     *  - equal hashes/thresholds with unequal samples identify kernel drift;
     *  - equal samples with unequal compact results identify reducer drift.
     *
     * No pointer is stored in the record. It is a trivially copyable shared ABI
     * consumed by CUDA, ROCm, and exceptional-path host diagnostics.
     */
    struct alignas(8) MTPFirstTransactionDiagnosticRecord
    {
        uint32_t valid = 0; ///< Written last by lane zero after the record is complete.
        uint32_t version = kMTPFirstTransactionDiagnosticVersion;
        uint64_t threshold_seed = 0;
        int32_t threshold_base_position = -1;
        int32_t threshold_position_offset = 0;
        int32_t comparison_row_count = 0;
        int32_t top_k = 0;
        int32_t transaction_count = -1;
        int32_t transaction_commit_budget = 0;
        int32_t leading_committed_output_count = 0;
        int32_t verifier_input_tokens[kSpeculativeBatchMaxOutputTokens] = {};
        int32_t sampled_target_tokens[kSpeculativeBatchMaxOutputTokens] = {};
        int32_t sampled_matches_verifier_input[kSpeculativeBatchMaxOutputTokens] = {};
        uint32_t threshold_bits[kSpeculativeBatchMaxOutputTokens] = {};
        uint64_t target_distribution_hashes[kSpeculativeBatchMaxOutputTokens] = {};
        int32_t output_tokens[kSpeculativeBatchMaxOutputTokens] = {};
        int32_t output_meta[kSpeculativeBatchMetaCount] = {};

        /*
         * Proposal-side evidence is written by the captured draft publication
         * fragments before the verifier runs.  Each digest covers the exact
         * 32-bit words of one current sidecar row.  The word count is retained
         * beside the hash so absent model-specific boundaries cannot compare
         * equal to a real zero-filled tensor by accident.
         */
        int32_t draft_diagnostic_depth = 0;
        int32_t draft_condition_tokens[kSpeculativeBatchMaxRows] = {};
        int32_t draft_position_ids[kSpeculativeBatchMaxRows] = {};
        uint32_t
            draft_boundary_word_counts[kSpeculativeBatchMaxRows]
                                      [kMTPFirstTransactionDraftBoundaryCount] = {};
        uint64_t
            draft_boundary_hashes[kSpeculativeBatchMaxRows]
                                  [kMTPFirstTransactionDraftBoundaryCount] = {};
    };
    static_assert(
        sizeof(MTPFirstTransactionDiagnosticRecord) % sizeof(int32_t) == 0,
        "The arena stores the first-transaction diagnostic as whole INT32 words");

    /** @brief Mutually exclusive views of the SAME already admitted arena bank.
     * No mode owns concurrent bytes; capture binds exactly one interpretation.
     */
    union alignas(MTPFirstTransactionDiagnosticRecord) MTPDiagnosticRecordStorage
    {
        MTPFirstTransactionDiagnosticRecord first_transaction;
        MTPDepthTransactionTrace depth_transaction_trace;
        /** @brief Host terminal destination starts the transaction trace view without allocating. */
        MTPDiagnosticRecordStorage() : depth_transaction_trace{} {}
    };
    static_assert(sizeof(MTPDiagnosticRecordStorage) == sizeof(MTPFirstTransactionDiagnosticRecord));
    static_assert(alignof(MTPDiagnosticRecordStorage) == alignof(MTPFirstTransactionDiagnosticRecord));
    static_assert(std::is_trivially_copyable_v<MTPDiagnosticRecordStorage>);

    /**
     * @brief Return the exact IEEE-754 bit pattern used by sampling math.
     *
     * CUDA and HIP both support this scalar union representation in device
     * code. Recording bits rather than formatting floats on-device preserves
     * byte equality and leaves presentation to the fatal host diagnostic.
     */
    LLAMINAR_SAMPLING_HD uint32_t sampling_float_bits(float value)
    {
        union FloatBits
        {
            float fp32;
            uint32_t bits;
        } converted{};
        converted.fp32 = value;
        return converted.bits;
    }

    /**
     * @brief Append one 32-bit word to a byte-ordered FNV-1a diagnostic hash.
     */
    LLAMINAR_SAMPLING_HD uint64_t append_diagnostic_u32_fnv1a(
        uint64_t hash,
        uint32_t value)
    {
        constexpr uint64_t kFNVPrime = 1099511628211ULL;
        for (unsigned int byte = 0; byte < sizeof(value); ++byte)
        {
            hash ^= static_cast<uint8_t>(value >> (byte * 8U));
            hash *= kFNVPrime;
        }
        return hash;
    }

    /**
     * @brief Hash one compact target row in its serial sampling scan order.
     */
    LLAMINAR_SAMPLING_HD uint64_t hash_compact_distribution_exact(
        const int32_t *token_ids,
        const float *probabilities,
        int top_k)
    {
        uint64_t hash = 1469598103934665603ULL;
        for (int column = 0; column < top_k; ++column)
        {
            hash = append_diagnostic_u32_fnv1a(
                hash,
                static_cast<uint32_t>(token_ids[column]));
            hash = append_diagnostic_u32_fnv1a(
                hash,
                sampling_float_bits(probabilities[column]));
        }
        return hash;
    }

    /**
     * @brief Populate one deterministic row of transaction-zero evidence.
     *
     * Every physical diagnostic row is initialized, including rows outside the
     * active depth. This prevents stale bytes from an earlier request from
     * creating a false mirrored mismatch when two participants previously ran
     * different verifier depths.
     */
    LLAMINAR_SAMPLING_HD void record_mtp_first_transaction_sample_row(
        MTPFirstTransactionDiagnosticRecord *record,
        int row,
        bool active,
        const int32_t *target_token_ids,
        const float *target_probabilities,
        int top_k,
        const int32_t *verifier_input_tokens,
        int comparison_row_count,
        float threshold,
        int32_t sampled_token)
    {
        if (!record || row < 0 ||
            row >= kSpeculativeBatchMaxOutputTokens)
        {
            return;
        }

        record->verifier_input_tokens[row] =
            active && verifier_input_tokens
                ? verifier_input_tokens[row]
                : -1;
        record->sampled_target_tokens[row] =
            active ? sampled_token : -1;
        record->sampled_matches_verifier_input[row] =
            active && row < comparison_row_count && verifier_input_tokens
                ? (sampled_token == verifier_input_tokens[row + 1] ? 1 : 0)
                : -1;
        record->threshold_bits[row] =
            active ? sampling_float_bits(threshold) : 0u;
        record->target_distribution_hashes[row] =
            active && target_token_ids && target_probabilities
                ? hash_compact_distribution_exact(
                      target_token_ids,
                      target_probabilities,
                      top_k)
                : 0ULL;
    }

    /**
     * @brief Complete transaction-zero evidence after compact reduction.
     *
     * This function is called by lane zero only, after the workgroup barrier
     * and after the ordinary serial-equivalent reducer has populated its output
     * rows. `valid` is written last so an event-ordered observer can reject an
     * incomplete or ABI-incompatible record without guessing.
     */
    LLAMINAR_SAMPLING_HD void finalize_mtp_first_transaction_diagnostic(
        MTPFirstTransactionDiagnosticRecord *record,
        uint64_t threshold_seed,
        int threshold_base_position,
        int threshold_position_offset,
        int comparison_row_count,
        int top_k,
        int transaction_count,
        int transaction_commit_budget,
        int leading_committed_output_count,
        const int32_t *output_tokens,
        int output_token_capacity,
        const int32_t *output_meta)
    {
        if (!record)
            return;

        record->valid = 0;
        record->version = kMTPFirstTransactionDiagnosticVersion;
        record->threshold_seed = threshold_seed;
        record->threshold_base_position = threshold_base_position;
        record->threshold_position_offset = threshold_position_offset;
        record->comparison_row_count = comparison_row_count;
        record->top_k = top_k;
        record->transaction_count = transaction_count;
        record->transaction_commit_budget = transaction_commit_budget;
        record->leading_committed_output_count =
            leading_committed_output_count;

        for (int slot = 0;
             slot < kSpeculativeBatchMaxOutputTokens;
             ++slot)
        {
            record->output_tokens[slot] =
                output_tokens && slot < output_token_capacity
                    ? output_tokens[slot]
                    : -1;
        }
        for (int field = 0; field < kSpeculativeBatchMetaCount; ++field)
        {
            record->output_meta[field] =
                output_meta ? output_meta[field] : 0;
        }
        record->valid = 1;
    }

    /**
     * @brief Value-owned explicit thresholds captured with one GPU launch.
     *
     * Production seeded MTP derives these values from device-owned logical
     * positions, but explicit-threshold integration probes still need a stable
     * graph-capturable launch ABI. Passing one bounded aggregate avoids a
     * depth-specialized argument list and keeps every runtime row addressable.
     */
    struct SpeculativeBatchThresholdParameters
    {
        float accept[kSpeculativeBatchMaxRows] = {};
        float residual[kSpeculativeBatchMaxRows] = {};
    };

    /**
     * @brief Value-owned host-token inputs for the diagnostic batch verifier.
     *
     * The production GPU path reads sampled draft tokens from device buffers.
     * This aggregate exists for explicit low-level probes and contains no
     * pointers whose lifetime could outlive graph capture.
     */
    struct SpeculativeBatchHostParameters
    {
        int draft_tokens[kSpeculativeBatchMaxRows] = {};
        SpeculativeBatchThresholdParameters thresholds{};
    };

    enum SpeculativeBatchMetaIndex : int
    {
        kSpecBatchMetaOk = 0,
        kSpecBatchMetaOutputCount = 1,
        kSpecBatchMetaAcceptedSpeculativePrefix = 2,
        kSpecBatchMetaTargetVerifierStateCommitCount = 3,
        kSpecBatchMetaReadyToken = 4,
        kSpecBatchMetaRejectedVerifiedToken = 5,
        kSpecBatchMetaStoppedOnOutput = 6,
        kSpecBatchMetaAllSpeculativeAccepted = 7,
        kSpecBatchMetaConsumedVerifierRows = 8,
        kSpecBatchMetaSampledTerminal = 9,
        kSpecBatchMetaCommitBoundaryClipped = 10,
        /**
         * Number of leading compact output rows emitted by an earlier transaction.
         *
         * A rejected correction token is returned to the caller immediately, then
         * carried as row zero of the next verifier transaction so the model can
         * consume it as the next condition.  The row remains part of the compact
         * output/state-publication shape, but it must not advance a serial decode
         * cadence for a second time.
         */
        kSpecBatchMetaLeadingCommittedOutputCount = 11
    };

    /**
     * @brief Publish the canonical byte-stable invalid compact outcome.
     *
     * A fused verifier may discover a fatal device-controller violation before
     * it can enter the ordinary serial-equivalent reducer.  The controller owns
     * the precise error code, while this compact ABI communicates only whether
     * an outcome is consumable.  Clearing every metadata word and poisoning
     * every token slot therefore gives all CUDA, ROCm, and CPU callers the same
     * deterministic invalid value instead of exposing bytes left by a previous
     * activation that happened to share the arena allocation.
     *
     * The helper tolerates either destination being null so validation paths can
     * initialize every destination that is structurally available before they
     * return.  A non-positive token capacity simply means there are no token
     * slots whose bytes can be made authoritative.
     *
     * @param out_tokens Compact token destination, or nullptr when unavailable.
     * @param out_token_capacity Number of writable token slots.
     * @param out_meta Fixed-width compact metadata destination, or nullptr.
     */
    LLAMINAR_SAMPLING_HD void initialize_invalid_speculative_batch_outcome(
        int *out_tokens,
        int out_token_capacity,
        int *out_meta)
    {
        if (out_tokens && out_token_capacity > 0)
        {
            for (int i = 0; i < out_token_capacity; ++i)
                out_tokens[i] = -1;
        }
        if (out_meta)
        {
            for (int i = 0; i < kSpeculativeBatchMetaCount; ++i)
                out_meta[i] = 0;
        }
    }

    /**
     * @brief Explicit generation algorithm admitted before captured execution.
     *
     * Ordinary is a distinct algorithm, not fixed-depth MTP with zero drafts.
     * Its tag fits the existing controller policy word; no new arena storage
     * or per-request allocation is required.
     */
    enum class DeviceGenerationPolicyMode : int
    {
        Fixed = 0,
        Observe = 1,
        Dynamic = 2,
        Ordinary = 3,
        /** Consume exactly one admitted token without invoking a sampler. */
        ForwardOnly = 4,
    };

    /**
     * @brief Fixed-width request policy consumed by the resident generation controller.
     *
     * Floating-point policy thresholds are converted to parts-per-million by
     * request admission. Device transitions can consequently compare integer
     * counters with a fixed arithmetic order on CUDA and ROCm, and CPU tests can
     * prove the same decisions without backend-specific floating-point drift.
     */
    struct DeviceGenerationPolicy
    {
        static constexpr int kRateScale = 1'000'000;
        static constexpr int kMaximumSupportedDraftDepth =
            kMaximumSupportedMTPDraftDepth;

        DeviceGenerationPolicyMode mode =
            DeviceGenerationPolicyMode::Fixed;
        int initial_depth = 1;
        int minimum_depth = 1;
        int maximum_depth = 1;
        int window_size = 16;
        int minimum_samples = 4;
        int cooldown_steps = 8;
        int promote_consecutive_windows = 3;
        int promote_full_accept_rate_ppm = kRateScale;
        int demote_zero_accept_rate_ppm = 300'000;
        int demote_acceptance_rate_ppm = 550'000;
        MTPLearnedDepthPolicyContext learned;
        bool enable_per_hop_stopping = false;

        /** @return Every immutable admission policy field, excluding all live controller state. */
        bool operator==(const DeviceGenerationPolicy &) const = default;

        /**
         * @brief Construct a hard-pinned policy for tests and fixed-depth lanes.
         */
        LLAMINAR_SAMPLING_HD static DeviceGenerationPolicy fixed(
            int depth)
        {
            DeviceGenerationPolicy policy;
            policy.mode = DeviceGenerationPolicyMode::Fixed;
            policy.initial_depth = depth;
            policy.minimum_depth = depth;
            policy.maximum_depth = depth;
            return policy;
        }

        /**
         * @brief Admit ordinary sampling without any draft or verifier capacity.
         * @return Canonical ordinary policy; fixed(0) remains invalid.
         *
         * All speculative-only fields are zero so cache identity cannot vary
         * with irrelevant MTP defaults. The distinct mode is what permits this
         * policy, never the mere presence of a zero draft count.
         */
        LLAMINAR_SAMPLING_HD static DeviceGenerationPolicy ordinary()
        {
            DeviceGenerationPolicy policy;
            policy.mode = DeviceGenerationPolicyMode::Ordinary;
            policy.initial_depth = 0;
            policy.minimum_depth = 0;
            policy.maximum_depth = 0;
            policy.window_size = 0;
            policy.minimum_samples = 0;
            policy.cooldown_steps = 0;
            policy.promote_consecutive_windows = 0;
            policy.promote_full_accept_rate_ppm = 0;
            policy.demote_zero_accept_rate_ppm = 0;
            policy.demote_acceptance_rate_ppm = 0;
            return policy;
        }

        /** @return Whether this policy selects the non-speculative algorithm. */
        LLAMINAR_SAMPLING_HD bool isOrdinary() const
        {
            return mode == DeviceGenerationPolicyMode::Ordinary;
        }

        /**
         * @brief Reuse the ordinary model program for a forward-only call.
         * @return Explicit no-response operation, not zero-budget generation.
         *
         * Prefix restore and forced-token admission need the same model body
         * without advancing the sampler. The operation occupies the existing
         * policy word and requires no parallel controller or extra executable.
         */
        LLAMINAR_SAMPLING_HD static DeviceGenerationPolicy forwardOnly()
        {
            auto policy = ordinary();
            policy.mode = DeviceGenerationPolicyMode::ForwardOnly;
            return policy;
        }

        /** @return Whether the admitted operation has no sampling/response work. */
        LLAMINAR_SAMPLING_HD bool isForwardOnly() const
        {
            return mode == DeviceGenerationPolicyMode::ForwardOnly;
        }

        /**
         * @brief Validate all fields without consulting host configuration.
         */
        LLAMINAR_SAMPLING_HD bool valid() const
        {
            if (isOrdinary() || isForwardOnly())
            {
                return initial_depth == 0 && minimum_depth == 0 &&
                       maximum_depth == 0 && window_size == 0 &&
                       minimum_samples == 0 && cooldown_steps == 0 &&
                       promote_consecutive_windows == 0 &&
                       promote_full_accept_rate_ppm == 0 &&
                       demote_zero_accept_rate_ppm == 0 &&
                       demote_acceptance_rate_ppm == 0 && !learned.enabled && learned.valid();
            }
            const bool mode_valid =
                mode == DeviceGenerationPolicyMode::Fixed ||
                mode == DeviceGenerationPolicyMode::Observe ||
                mode == DeviceGenerationPolicyMode::Dynamic;
            const bool rates_valid =
                promote_full_accept_rate_ppm >= 0 &&
                promote_full_accept_rate_ppm <= kRateScale &&
                demote_zero_accept_rate_ppm >= 0 &&
                demote_zero_accept_rate_ppm <= kRateScale &&
                demote_acceptance_rate_ppm >= 0 &&
                demote_acceptance_rate_ppm <= kRateScale;
            return mode_valid && learned.valid() &&
                   (!learned.enabled || mode == DeviceGenerationPolicyMode::Dynamic) &&
                   (!enable_per_hop_stopping || mode == DeviceGenerationPolicyMode::Dynamic) && minimum_depth > 0 &&
                   maximum_depth >= minimum_depth &&
                   maximum_depth <= kMaximumSupportedDraftDepth &&
                   initial_depth >= minimum_depth &&
                   initial_depth <= maximum_depth && window_size > 0 &&
                   minimum_samples > 0 && cooldown_steps >= 0 &&
                   promote_consecutive_windows > 0 && rates_valid &&
                   (mode != DeviceGenerationPolicyMode::Fixed ||
                    (minimum_depth == maximum_depth &&
                     initial_depth == minimum_depth));
        }
    };

    /**
     * @brief Stable control-word layout for a device-owned generation request.
     *
     * A speculative verifier transaction produces a compact token row and a
     * metadata row.  Production GPU generation must be able to consume many of
     * those transactions without asking the host how many response tokens have
     * already been emitted, whether a rejected correction row is being carried
     * into the next verifier, or whether the request has reached its terminal
     * budget.  These words are the single device-resident authority for those
     * facts.
     *
     * The layout intentionally contains only fixed-width INT32 values.  CUDA and
     * ROCm kernels can therefore share the exact transition helper below, while
     * CPU unit tests can exhaustively prove the same state machine without a GPU.
     * The response-token payload lives in a separate persistent arena row.
     */
    // The lightweight layout is also consumed by native model-work counters.


    static_assert(DeviceGenerationPolicy::kMaximumSupportedDraftDepth <= 15,
        "Controller transaction trace requires explicit schema expansion beyond four-bit draft depths");

    /**
     * @brief Response ownership of verifier row zero at controller admission.
     *
     * Every grouped verifier transaction begins with one condition row. At an
     * ordinary prefill or accepted-token boundary that row has not crossed the
     * current response boundary and must be appended if it becomes visible. A
     * rejection boundary is different: its correction token was emitted by the
     * preceding controller, but the state produced by consuming that token has
     * not yet been committed. The following verifier therefore consumes the
     * correction as row zero while excluding it from its new response ledger.
     *
     * This enum is shared by host admission, CUDA, ROCm, and the device control
     * transition helper so the distinction cannot be inferred from token values
     * or reconstructed independently by a backend.
     */
    enum class DeviceGenerationLeadingRowDisposition : int32_t
    {
        /** Row zero has not yet been returned to the caller. */
        PendingResponse = 0,
        /** Row zero was returned by the immediately preceding controller. */
        AlreadyEmitted = 1,
    };

    /** @return true when @p disposition is one legal admission value. */
    LLAMINAR_SAMPLING_HD bool valid_device_generation_leading_row_disposition(
        DeviceGenerationLeadingRowDisposition disposition)
    {
        return disposition ==
                   DeviceGenerationLeadingRowDisposition::PendingResponse ||
               disposition ==
                   DeviceGenerationLeadingRowDisposition::AlreadyEmitted;
    }

    /** @return Stable control-word value for @p disposition, or `-1` if invalid. */
    LLAMINAR_SAMPLING_HD int device_generation_leading_committed_output_count(
        DeviceGenerationLeadingRowDisposition disposition)
    {
        return valid_device_generation_leading_row_disposition(disposition)
                   ? static_cast<int>(disposition)
                   : -1;
    }

    /**
     * @brief Validate operation, response budget and initial frontier together.
     * @param policy Explicit model-forward or generation operation.
     * @param max_new_tokens Response budget; zero only for ForwardOnly.
     * @param disposition Ownership of the initial condition token.
     * @return Whether admission has an unambiguous device-side lifecycle.
     */
    LLAMINAR_SAMPLING_HD bool valid_device_generation_admission(
        const DeviceGenerationPolicy &policy, int max_new_tokens,
        DeviceGenerationLeadingRowDisposition disposition)
    {
        return policy.valid() && valid_device_generation_leading_row_disposition(disposition) &&
            (policy.isForwardOnly()
                ? max_new_tokens == 0 && disposition == DeviceGenerationLeadingRowDisposition::AlreadyEmitted
                : max_new_tokens > 0);
    }

    /**
     * @brief Fatal validation failures reported by the generation controller.
     *
     * The controller never repairs or truncates malformed production output.
     * A non-zero value invalidates the request and is surfaced by the single
     * terminal materialization.  This prevents a GPU request from limping on
     * after a stale mailbox, response-budget overrun, or compact-ABI drift.
     */
    enum class DeviceGenerationError : int
    {
        None = 0,
        InvalidInitialization = 1,
        InvalidController = 2,
        InvalidCompactOutcome = 3,
        LeadingCommittedRowMismatch = 4,
        EmptyTransaction = 5,
        ResponseBudgetExceeded = 6,
        ResponseCapacityExceeded = 7,
        InvalidVerifierCounts = 8,
        InvalidPublicationMetadata = 9,
        InvalidDepthPolicy = 10,
        InvalidDepthSelector = 11,
        InvalidMaintenanceState = 12,
        InvalidVerifierTransactionIdentity = 13,
        InvalidOrdinarySample = 14,
        InvalidOrdinaryTransition = 15,
        InvalidContinuation = 16,
        InvalidRequestSeed = 17, ///< A captured verifier consumed an unadmitted zero seed.
        ImmutableStorageFailure = 18, ///< Captured immutable RAM/mmap row service failed authenticated native I/O.
        InvalidDepthTransactionTrace = 19, ///< Diagnostic transaction trace binding/count is malformed or exceeded its bounded bank.
    };

    /**
     * @brief Immutable host-scheduler view of one device-owned transaction.
     *
     * HIP graph replay currently has no native conditional-node equivalent.  A
     * host scheduler consequently needs to know whether another captured graph
     * transaction is required and which pre-captured depth branch to submit.
     * It must not receive the generation controller, compact verifier outcome,
     * response tokens, cache positions, or sampler state.  This fixed-size ABI
     * is the only intermediate device-to-host payload permitted by that policy.
     *
     * The record is a value snapshot, never an authority.  Its lifecycle fields
     * identify the admitted request and arena generation; its decision fields
     * are copied from the authoritative controller by a graph-captured device
     * kernel.  The host may validate and schedule from these words but may never
     * upload a modified ticket or derive live inference state from it.
     */
    struct DeviceGenerationDispatchTicket
    {
        static constexpr uint32_t kMagic = 0x4D545044u; // "MTPD"
        static constexpr uint32_t kABIVersion = 3u;
        static constexpr uint32_t kWordCount = 14u;
        static constexpr size_t kWireBytes =
            static_cast<size_t>(kWordCount) * sizeof(uint32_t);

        uint32_t magic = 0;
        uint32_t abi_version = 0;
        uint32_t session_epoch_low = 0;
        uint32_t session_epoch_high = 0;
        uint32_t workspace_generation_low = 0;
        uint32_t workspace_generation_high = 0;
        int32_t healthy = 0;
        int32_t complete = 0;
        int32_t transaction_count = 0;
        int32_t next_draft_depth = 0;
        int32_t error_code = 0;
        int32_t maintenance_due = 0;
        /**
         * Cumulative logical response tokens committed by the device owner.
         *
         * This is cadence evidence only.  A hosted HIP scheduler may publish
         * the positive delta to background ExpertOverlay maintenance after it
         * retires the matching sparse graph sequence.  It must never use this
         * value to reconstruct response contents or mutate generation state.
         */
        int32_t committed_output_tokens = 0;
        /**
         * Immutable 1-bit branch selector for device-resident H-14 prompt-suffix
         * drafting (`0` = retained neural sidecar branch, `1` = retained zero-sidecar
         * suffix verifier branch). Exposes no draft tokens or mutable model state.
         */
        int32_t next_suffix_active = 0;

        /** @brief Reconstruct the request epoch without relying on host layout. */
        LLAMINAR_SAMPLING_HD uint64_t sessionEpoch() const
        {
            return static_cast<uint64_t>(session_epoch_low) |
                   (static_cast<uint64_t>(session_epoch_high) << 32u);
        }

        /** @brief Reconstruct the arena generation carried by the ticket. */
        LLAMINAR_SAMPLING_HD uint64_t workspaceGeneration() const
        {
            return static_cast<uint64_t>(workspace_generation_low) |
                   (static_cast<uint64_t>(workspace_generation_high) << 32u);
        }

        /** @brief Check only the stable wire-format identity. */
        LLAMINAR_SAMPLING_HD bool hasValidABI() const
        {
            return magic == kMagic && abi_version == kABIVersion;
        }

        /**
         * @brief Authenticate this snapshot against the active request owner.
         *
         * Transaction zero is the fresh native admission snapshot. Only an
         * explicitly authenticated ContinueResponse start may select its first
         * retained branch from that ticket. Ordinary completed-transaction
         * observers require strictly positive contiguous ordinals.
         */
        LLAMINAR_SAMPLING_HD bool matchesLifecycle(
            uint64_t expected_session_epoch,
            uint64_t expected_workspace_generation) const
        {
            return hasValidABI() &&
                   sessionEpoch() == expected_session_epoch &&
                   workspaceGeneration() == expected_workspace_generation &&
                   (healthy == 0 || healthy == 1) &&
                   (complete == 0 || complete == 1) &&
                   transaction_count >= 0 && next_draft_depth >= 0 &&
                   maintenance_due >= 0 && maintenance_due <= 1 &&
                   committed_output_tokens >= 0 &&
                   (next_suffix_active == 0 || next_suffix_active == 1);
        }

        /** @brief Compare only fields that must agree across mirrored ranks. */
        LLAMINAR_SAMPLING_HD bool hasSameDispatchDecision(
            const DeviceGenerationDispatchTicket &other) const
        {
            return healthy == other.healthy && complete == other.complete &&
                   transaction_count == other.transaction_count &&
                   next_draft_depth == other.next_draft_depth &&
                   error_code == other.error_code &&
                   maintenance_due == other.maintenance_due &&
                   committed_output_tokens ==
                       other.committed_output_tokens &&
                   next_suffix_active == other.next_suffix_active;
        }
    };

    static_assert(
        sizeof(DeviceGenerationDispatchTicket) ==
        DeviceGenerationDispatchTicket::kWireBytes);

    /**
     * @brief Compare every immutable depth-policy word with its admitted value.
     * @param control Resident or terminal controller row; never null.
     * @param policy Immutable request policy to authenticate.
     * @return Whether continuation and terminal publication retain that policy.
     */
    LLAMINAR_SAMPLING_HD bool device_generation_policy_matches(
        const int *control, const DeviceGenerationPolicy &policy)
    {
        return control[kDeviceGenerationControlDepthPolicyMode] == static_cast<int>(policy.mode) &&
            control[kDeviceGenerationControlInitialDraftDepth] == policy.initial_depth &&
            control[kDeviceGenerationControlMinimumDraftDepth] == policy.minimum_depth &&
            control[kDeviceGenerationControlMaximumDraftDepth] == policy.maximum_depth &&
            control[kDeviceGenerationControlDepthWindowSize] == policy.window_size &&
            control[kDeviceGenerationControlDepthMinimumSamples] == policy.minimum_samples &&
            control[kDeviceGenerationControlDepthCooldownSteps] == policy.cooldown_steps &&
            control[kDeviceGenerationControlDepthPromoteConsecutiveWindows] == policy.promote_consecutive_windows &&
            control[kDeviceGenerationControlDepthPromoteFullAcceptRatePPM] == policy.promote_full_accept_rate_ppm &&
            control[kDeviceGenerationControlDepthDemoteZeroAcceptRatePPM] == policy.demote_zero_accept_rate_ppm &&
            control[kDeviceGenerationControlDepthDemoteAcceptanceRatePPM] == policy.demote_acceptance_rate_ppm &&
            control[kDeviceGenerationControlLearnedDepthEnabled] == static_cast<int>(policy.learned.enabled) &&
            control[kDeviceGenerationControlLearnedDepthBackend] == static_cast<int>(policy.learned.backend) &&
            control[kDeviceGenerationControlLearnedDepthModelClass] == static_cast<int>(policy.learned.model_class) &&
            control[kDeviceGenerationControlLearnedDepthVerifyMode] == static_cast<int>(policy.learned.verify_mode) &&
            control[kDeviceGenerationControlLearnedScopeWidthPolicy] == static_cast<int>(policy.learned.scope.verifier_width_policy) &&
            control[kDeviceGenerationControlLearnedScopeTPWidth] == static_cast<int>(policy.learned.scope.tp_width) &&
            control[kDeviceGenerationControlLearnedScopePPStages] == static_cast<int>(policy.learned.scope.pp_stages) &&
            control[kDeviceGenerationControlLearnedScopeRetainedDepth] == static_cast<int>(policy.learned.scope.retained_depth) &&
            control[kDeviceGenerationControlLearnedScopeHiddenDim] == static_cast<int>(policy.learned.scope.hidden_dim) &&
            control[kDeviceGenerationControlLearnedScopeMainLayers] == static_cast<int>(policy.learned.scope.main_layers) &&
            control[kDeviceGenerationControlLearnedScopeExpertCount] == static_cast<int>(policy.learned.scope.expert_count) &&
            control[kDeviceGenerationControlLearnedScopeExpertsPerToken] == static_cast<int>(policy.learned.scope.experts_per_token) &&
            control[kDeviceGenerationControlLearnedScopeComputeCapabilityMajor] == policy.learned.scope.compute_capability_major &&
            control[kDeviceGenerationControlLearnedScopeComputeCapabilityMinor] == policy.learned.scope.compute_capability_minor &&
            control[kDeviceGenerationControlMtp2PerHopStopEnabled] ==
                ((policy.mode == DeviceGenerationPolicyMode::Dynamic && policy.enable_per_hop_stopping) ? 1 : 0);
    }

    /**
     * @brief Initialize the stable identity of a host-scheduling ticket.
     *
     * This runs in the same admission kernel that initializes the authoritative
     * generation controller.  No host-side ticket image is uploaded, so a stale
     * pinned destination can never seed device execution state.
     */
    LLAMINAR_SAMPLING_HD bool initialize_device_generation_dispatch_ticket(
        uint64_t session_epoch,
        uint64_t workspace_generation,
        DeviceGenerationDispatchTicket *ticket)
    {
        if (!ticket || session_epoch == 0 || workspace_generation == 0)
            return false;

        ticket->magic = DeviceGenerationDispatchTicket::kMagic;
        ticket->abi_version = DeviceGenerationDispatchTicket::kABIVersion;
        ticket->session_epoch_low = static_cast<uint32_t>(session_epoch);
        ticket->session_epoch_high = static_cast<uint32_t>(session_epoch >> 32u);
        ticket->workspace_generation_low =
            static_cast<uint32_t>(workspace_generation);
        ticket->workspace_generation_high =
            static_cast<uint32_t>(workspace_generation >> 32u);
        ticket->healthy = 0;
        ticket->complete = 0;
        ticket->transaction_count = 0;
        ticket->next_draft_depth = 0;
        ticket->error_code =
            static_cast<int32_t>(DeviceGenerationError::InvalidInitialization);
        ticket->maintenance_due = 0;
        ticket->committed_output_tokens = 0;
        ticket->next_suffix_active = 0;
        return true;
    }

    /**
     * @brief Invalidate a resident generation request after a fatal transition.
     *
     * Keeping failure publication in a named host/device helper avoids
     * compiler-specific device lambdas and gives CUDA, ROCm, and CPU tests one
     * exact fail-hard state.  A failed request is terminal: later graph replays
     * observe `Ok == 0`, publish no commit budget, and preserve the first error
     * code for terminal materialization.
     *
     * @param control Mutable controller row, or nullptr when pointer validation
     *        itself failed.
     * @param error Stable error code to surface at the request boundary.
     * @return Always false, allowing callers to return the transition result.
     */
    LLAMINAR_SAMPLING_HD bool fail_device_generation_control(
        int *control,
        DeviceGenerationError error)
    {
        if (control)
        {
            control[kDeviceGenerationControlOk] = 0;
            control[kDeviceGenerationControlRequestComplete] = 1;
            control[kDeviceGenerationControlTransactionCommitBudget] = 0;
            if (control[kDeviceGenerationControlErrorCode] ==
                static_cast<int>(DeviceGenerationError::None))
                control[kDeviceGenerationControlErrorCode] = static_cast<int>(error);
        }
        return false;
    }

    /**
     * @brief Validate the verifier row that will identify one controller commit.
     *
     * The active depth is device-owned.  Re-deriving it from host configuration
     * would make dynamic depth ambiguous and could certify a stale suffix from
     * the reusable verifier bank.  Only the target plus the selected number of
     * drafts are required to contain real token ids.
     *
     * @param verifier_input_tokens Request-local verifier row.
     * @param verifier_input_token_stride Physical row capacity in INT32 words.
     * @param control Request-local authoritative generation controller.
     * @return true when the complete active verifier prefix is materialized.
     */
    LLAMINAR_SAMPLING_HD bool valid_committed_verifier_identity_input(
        const int32_t *verifier_input_tokens,
        int verifier_input_token_stride,
        const int *control)
    {
        if (!verifier_input_tokens || !control)
            return false;
        const int draft_depth =
            control[kDeviceGenerationControlCurrentDraftDepth];
        if (draft_depth <= 0 ||
            draft_depth > kSpeculativeBatchMaxRows ||
            verifier_input_token_stride < draft_depth + 1)
        {
            return false;
        }
        for (int row = 0; row <= draft_depth; ++row)
        {
            if (verifier_input_tokens[row] < 0)
                return false;
        }
        return true;
    }

    /**
     * @brief Materialize a complete identity after response/state commit.
     *
     * Callers must invoke this only after
     * append_speculative_outcome_to_device_generation() has advanced the same
     * controller row. One GPU lane owns both operations, so writing @ref valid
     * last is sufficient; the producer event supplies the inter-stream and
     * device-to-host visibility edge.
     *
     * @param verifier_input_tokens Request-local verifier row validated before
     *        the response ledger was mutated.
     * @param verifier_input_token_stride Physical row capacity in INT32 words.
     * @param control Committed request-local generation controller.
     * @param record Request-local persistent identity destination.
     * @return true when a complete committed identity was published.
     */
    LLAMINAR_SAMPLING_HD bool publish_committed_verifier_identity(
        const int32_t *verifier_input_tokens,
        int verifier_input_token_stride,
        const int *control,
        MTPCommittedVerifierIdentityRecord *record)
    {
        if (!control)
            return false;

        /*
         * Dynamic policy observation may already have selected the *next*
         * transaction's depth.  The identity belongs to the transaction just
         * committed, so its immutable last-depth word is the only valid copy
         * extent here.
         */
        const int draft_depth =
            control[kDeviceGenerationControlLastTransactionDraftDepth];
        const int transaction_count =
            control[kDeviceGenerationControlTransactionCount];
        return materialize_committed_verifier_identity(
            verifier_input_tokens,
            verifier_input_token_stride,
            transaction_count,
            draft_depth,
            record);
    }

    /**
     * @brief Pack the only host-visible decision from authoritative device state.
     *
     * The helper deliberately accepts no response-token, compact-outcome, cache,
     * or sampler pointers.  This makes the HIP scheduling boundary incapable of
     * growing into a second inference-state owner.  A malformed maintenance
     * controller poisons the authoritative generation row before the ticket is
     * published, so all participants observe one fatal decision instead of
     * selecting divergent collective graphs.
     *
     * @param control Authoritative generation controller row.
     * @param maintenance_due Optional device-owned MoE maintenance predicate.
     *        Null means the graph has no maintenance transaction.
     * @param ticket Admission-initialized persistent ticket destination.
     * @return true when a structurally valid ticket snapshot was published.
     */
    LLAMINAR_SAMPLING_HD bool publish_device_generation_dispatch_ticket(
        int *control,
        const uint32_t *maintenance_due,
        DeviceGenerationDispatchTicket *ticket,
        const uint32_t *next_suffix_active = nullptr)
    {
        if (!control || !ticket || !ticket->hasValidABI())
            return false;

        const uint32_t due = maintenance_due ? *maintenance_due : 0u;
        if (due > 1u)
        {
            fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidMaintenanceState);
        }

        ticket->healthy = control[kDeviceGenerationControlOk];
        ticket->complete = control[kDeviceGenerationControlRequestComplete];
        ticket->transaction_count =
            control[kDeviceGenerationControlTransactionCount];
        ticket->next_draft_depth =
            control[kDeviceGenerationControlCurrentDraftDepth];
        ticket->error_code = control[kDeviceGenerationControlErrorCode];
        ticket->maintenance_due = due <= 1u ? static_cast<int32_t>(due) : 0;
        ticket->committed_output_tokens =
            control[kDeviceGenerationControlResponseTokenCount];
        const uint32_t suffix_flag = next_suffix_active ? *next_suffix_active : 0u;
        ticket->next_suffix_active = (suffix_flag != 0u) ? 1 : 0;
        return true;
    }

    /**
     * @brief Validate measured confirmation/gate ownership before mutation.
     * @param control Sole resident learner row, read-only.
     * @param current Actual selector. @param minimum Admitted lower bound.
     * @param maximum Admitted upper bound. @param required Confirmation threshold.
     * @param minimum_samples Actual Pending comparison minimum.
     * @return Whether existing words26/39 and independent gate state are coherent.
     */
    LLAMINAR_DEPTH_CONTROL_HD bool valid_device_generation_measured_confirmation(
        const int *control, int current, int minimum, int maximum,
        int required, int minimum_samples);

    /**
     * @brief Initialize one persistent device generation controller row.
     *
     * This helper is called by a tiny explicit-stream backend kernel at request
     * admission.  The host supplies immutable request policy exactly once; all
     * later transaction counts and boundaries are device-owned.
     *
     * @param max_new_tokens Number of response tokens requested by the caller.
     * @param response_capacity Number of token slots in the persistent response
     *        row.  It must cover the complete request budget.
     * @param depth_policy Immutable ordinary or speculative request policy.
     * @param control Writable row with @ref kDeviceGenerationControlCount words.
     * @param initial_leading_row_disposition Whether verifier row zero is a new
     *        response token or an already-emitted correction carried from the
     *        preceding controller.
     * @param initialization Request identity and explicit fresh/continuation
     *        boundary. A continuation preserves only device-owned learner state;
     *        response and reporting counters restart for the next publication.
     * @return true when the initialized controller is valid.
     */
    LLAMINAR_SAMPLING_HD bool initialize_device_generation_control(
        int max_new_tokens,
        int response_capacity,
        const DeviceGenerationPolicy &depth_policy,
        int *control,
        DeviceGenerationLeadingRowDisposition
            initial_leading_row_disposition =
                DeviceGenerationLeadingRowDisposition::PendingResponse,
        const DeviceGenerationInitialization &initialization = {})
    {
        if (!control)
            return false;

        // Prefill is a real native forward before response admission. Its
        // first error belongs to the request, not the response window; only
        // the ordered request reset may clear it under this explicit policy.
        if (initialization.forward_failure_policy ==
                DeviceGenerationForwardFailurePolicy::PreserveUntilRequestReset &&
            control[kDeviceGenerationControlErrorCode] !=
                static_cast<int>(DeviceGenerationError::None))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidInitialization);

        const bool continuing = initialization.kind == DeviceGenerationAdmissionKind::ContinueResponse;
        if (continuing)
        {
            if (max_new_tokens <= 0 || response_capacity <= 0 || max_new_tokens > response_capacity ||
                !valid_device_generation_leading_row_disposition(initial_leading_row_disposition))
                return fail_device_generation_control(control, DeviceGenerationError::InvalidInitialization);
            // Neither a new epoch nor an unfinished/EOS/failed controller may
            // borrow adaptation from a previous response. Check before writes.
            if (!initialization.valid() ||
                !initialization.prior_tickets->matchesLifecycle(
                    initialization.session_epoch, initialization.workspace_generation) ||
                depth_policy.isForwardOnly() ||
                control[kDeviceGenerationControlOk] != 1 ||
                control[kDeviceGenerationControlRequestComplete] != 1 ||
                control[kDeviceGenerationControlModelStopped] != 0 ||
                control[kDeviceGenerationControlErrorCode] != static_cast<int>(DeviceGenerationError::None) ||
                control[kDeviceGenerationControlRemainingTokenCount] != 0 ||
                control[kDeviceGenerationControlTransactionCommitBudget] != 0 ||
                control[kDeviceGenerationControlTransactionCount] <= 0)
                return fail_device_generation_control(control, DeviceGenerationError::InvalidContinuation);
            if (!depth_policy.valid() || !device_generation_policy_matches(control, depth_policy) ||
                control[kDeviceGenerationControlCurrentDraftDepth] < depth_policy.minimum_depth ||
                control[kDeviceGenerationControlCurrentDraftDepth] > depth_policy.maximum_depth)
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            if (depth_policy.mode == DeviceGenerationPolicyMode::Dynamic &&
                resolveMTPDepthCostProfile(depth_policy.learned).active() &&
                !valid_device_generation_measured_confirmation(control,
                    control[kDeviceGenerationControlCurrentDraftDepth], depth_policy.minimum_depth,
                    depth_policy.maximum_depth, depth_policy.promote_consecutive_windows,
                    depth_policy.minimum_samples))
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
        }
        for (int i = 0; i < kDeviceGenerationControlCount; ++i)
        {
            // Partial observations, cooldown, hysteresis and the current
            // selector span response windows. Reporting counters do not: the
            // terminal consumer adds each window exactly once to PerfStats.
            const bool learner_word = i == kDeviceGenerationControlCurrentDraftDepth ||
                i == kDeviceGenerationControlDepthLastRecommendedDepth ||
                (i >= kDeviceGenerationControlDepthStepsSinceChange &&
                 i <= kDeviceGenerationControlDepthWindowAcceptedPrefixSum) ||
                (i >= kDeviceGenerationControlDepthUtilityPhase &&
                 i <= kDeviceGenerationControlDepthUtilityWindowEmitted) ||
                (i >= kDeviceGenerationControlMtp2PrefixHist0 &&
                 i <= kDeviceGenerationControlMtp2PrefixHist7) ||
                (i >= kDeviceGenerationControlMtp2EmaLBits &&
                 i <= kDeviceGenerationControlMtp2LambdaBits);
            // Fixed-head and adaptive PLE perform real native prefill before the first
            // response admission. Its request-reset owner already cleared these
            // observations. Keep that initial work once; continuation windows
            // restart observations so prior terminal totals are never added twice.
            const bool pre_response_lookup =
                !continuing &&
                initialization.forward_failure_policy ==
                    DeviceGenerationForwardFailurePolicy::PreserveUntilRequestReset &&
                i >= kDeviceGenerationControlFixedHeadCallsLow &&
                i <= kDeviceGenerationControlAdaptiveFailedFramesHigh;
            if ((!continuing || !learner_word) && !pre_response_lookup)
                control[i] = 0;
        }

        if (!initialization.valid() || max_new_tokens < 0 ||
            response_capacity <= 0 ||
            max_new_tokens > response_capacity)
        {
            control[kDeviceGenerationControlErrorCode] =
                static_cast<int>(DeviceGenerationError::InvalidInitialization);
            return false;
        }
        if (!depth_policy.valid())
        {
            control[kDeviceGenerationControlErrorCode] =
                static_cast<int>(DeviceGenerationError::InvalidDepthPolicy);
            return false;
        }
        const int initial_leading_committed_output_count =
            device_generation_leading_committed_output_count(
                initial_leading_row_disposition);
        if (!valid_device_generation_admission(
                depth_policy, max_new_tokens, initial_leading_row_disposition))
        {
            control[kDeviceGenerationControlErrorCode] =
                static_cast<int>(DeviceGenerationError::InvalidInitialization);
            return false;
        }

        control[kDeviceGenerationControlOk] = 1;
        control[kDeviceGenerationControlRemainingTokenCount] = max_new_tokens;
        // Explicit forced output may advance the logical-sequence mailbox
        // between publications. Its admitted condition owns this boundary;
        // the previous response's carry bit is not a second mailbox authority.
        control[kDeviceGenerationControlNextLeadingCommittedOutputCount] =
            initial_leading_committed_output_count;
        if (!continuing)
            control[kDeviceGenerationControlCurrentDraftDepth] = depth_policy.initial_depth;
        control[kDeviceGenerationControlInitialDraftDepth] = depth_policy.initial_depth;
        control[kDeviceGenerationControlActiveVerifierRowCount] =
            depth_policy.isOrdinary() || depth_policy.isForwardOnly()
                ? 0 : control[kDeviceGenerationControlCurrentDraftDepth] + 1;
        control[kDeviceGenerationControlMinimumDraftDepth] =
            depth_policy.minimum_depth;
        control[kDeviceGenerationControlMaximumDraftDepth] =
            depth_policy.maximum_depth;
        control[kDeviceGenerationControlDepthPolicyMode] =
            static_cast<int>(depth_policy.mode);
        control[kDeviceGenerationControlDepthWindowSize] =
            depth_policy.window_size;
        control[kDeviceGenerationControlDepthMinimumSamples] =
            depth_policy.minimum_samples;
        control[kDeviceGenerationControlDepthCooldownSteps] =
            depth_policy.cooldown_steps;
        control[kDeviceGenerationControlDepthPromoteConsecutiveWindows] =
            depth_policy.promote_consecutive_windows;
        control[kDeviceGenerationControlDepthPromoteFullAcceptRatePPM] =
            depth_policy.promote_full_accept_rate_ppm;
        control[kDeviceGenerationControlDepthDemoteZeroAcceptRatePPM] =
            depth_policy.demote_zero_accept_rate_ppm;
        control[kDeviceGenerationControlDepthDemoteAcceptanceRatePPM] =
            depth_policy.demote_acceptance_rate_ppm;
        if (!continuing)
        {
            control[kDeviceGenerationControlDepthStepsSinceChange] = depth_policy.cooldown_steps;
            control[kDeviceGenerationControlDepthLastRecommendedDepth] = depth_policy.initial_depth;
        }
        control[kDeviceGenerationControlLearnedDepthEnabled] = depth_policy.learned.enabled ? 1 : 0;
        control[kDeviceGenerationControlLearnedDepthBackend] = static_cast<int>(depth_policy.learned.backend);
        control[kDeviceGenerationControlLearnedDepthModelClass] = static_cast<int>(depth_policy.learned.model_class);
        control[kDeviceGenerationControlLearnedDepthVerifyMode] = static_cast<int>(depth_policy.learned.verify_mode);
        control[kDeviceGenerationControlLearnedScopeWidthPolicy] = static_cast<int>(depth_policy.learned.scope.verifier_width_policy);
        control[kDeviceGenerationControlLearnedScopeTPWidth] = static_cast<int>(depth_policy.learned.scope.tp_width);
        control[kDeviceGenerationControlLearnedScopePPStages] = static_cast<int>(depth_policy.learned.scope.pp_stages);
        control[kDeviceGenerationControlLearnedScopeRetainedDepth] = static_cast<int>(depth_policy.learned.scope.retained_depth);
        control[kDeviceGenerationControlLearnedScopeHiddenDim] = static_cast<int>(depth_policy.learned.scope.hidden_dim);
        control[kDeviceGenerationControlLearnedScopeMainLayers] = static_cast<int>(depth_policy.learned.scope.main_layers);
        control[kDeviceGenerationControlLearnedScopeExpertCount] = static_cast<int>(depth_policy.learned.scope.expert_count);
        control[kDeviceGenerationControlLearnedScopeExpertsPerToken] = static_cast<int>(depth_policy.learned.scope.experts_per_token);
        control[kDeviceGenerationControlLearnedScopeComputeCapabilityMajor] = depth_policy.learned.scope.compute_capability_major;
        control[kDeviceGenerationControlLearnedScopeComputeCapabilityMinor] = depth_policy.learned.scope.compute_capability_minor;

        // Initialize Dynamic MTP 2.0 (Regime B) per-transaction and renewal-rate state.
        control[kDeviceGenerationControlMtp2SurvivalBits] = mtp2::floatToWord(1.0f);
        control[kDeviceGenerationControlMtp2PerHopContinueFlag] =
            depth_policy.isOrdinary() || depth_policy.isForwardOnly() ? 0 : 1;
        control[kDeviceGenerationControlMtp2IssuedDraftCount] = 0;
        control[kDeviceGenerationControlMtp2PerHopStopEnabled] =
            (depth_policy.mode == DeviceGenerationPolicyMode::Dynamic &&
             depth_policy.enable_per_hop_stopping)
                ? 1
                : 0;
        if (!continuing)
        {
            mtp2::MTPPrefixHistogram32B::clear(
                control + kDeviceGenerationControlMtp2PrefixHist0);
            const int mtp2_idx = mtp2::selectGeneratedMTPDynamicPolicy2Index(
                depth_policy.learned.backend,
                depth_policy.learned.model_class,
                depth_policy.learned.verify_mode,
                depth_policy.learned.scope.verifier_width_policy,
                depth_policy.learned.scope.tp_width,
                depth_policy.learned.scope.pp_stages);
            const float raw_lambda = mtp2::lookupGeneratedMTP2InitialLambda(mtp2_idx);
            const float init_lambda = raw_lambda > 0.0f ? raw_lambda : 0.00025f;
            const float raw_prior = mtp2::lookupGeneratedMTP2PriorTokens(mtp2_idx);
            const float prior_l = raw_prior > 0.0f ? raw_prior : 4.0f;
            const float prior_t = prior_l / init_lambda;
            control[kDeviceGenerationControlMtp2EmaLBits] = mtp2::floatToWord(prior_l);
            control[kDeviceGenerationControlMtp2EmaTBits] = mtp2::floatToWord(prior_t);
            control[kDeviceGenerationControlMtp2LambdaBits] = mtp2::floatToWord(init_lambda);
        }

        return true;
    }

    /**
     * @brief Resolve the immutable Dynamic MTP 2.0 profile index from a resident
     *        generation controller row (`PRIV = 0`, pure scalar return).
     */
    LLAMINAR_SAMPLING_HD int
    resolve_device_generation_mtp2_policy_index(const int *control) noexcept
    {
        return mtp2::selectGeneratedMTPDynamicPolicy2Index(
            static_cast<MTPDepthPolicyBackend>(control[kDeviceGenerationControlLearnedDepthBackend]),
            static_cast<MTPDepthPolicyModelClass>(control[kDeviceGenerationControlLearnedDepthModelClass]),
            static_cast<MTPVerifyMode>(control[kDeviceGenerationControlLearnedDepthVerifyMode]),
            static_cast<MTPVerifierPhysicalWidthPolicy>(
                control[kDeviceGenerationControlLearnedScopeWidthPolicy]),
            control[kDeviceGenerationControlLearnedScopeTPWidth],
            control[kDeviceGenerationControlLearnedScopePPStages]);
    }

    /**
     * @brief Execute Track 106 per-hop confidence stopping right after draft
     *        hop `draft_slot` (`0..14`) publishes its token (`PRIV = 0`).
     *
     * Always stores packed Q15 confidence in `DraftConfQ0..7` for terminal
     * calibration telemetry (including `Fixed` mode `fixed_d15` capture).
     * In `Dynamic` mode, updates `S_{d+1} = S_d * phi(q_d)`, compares against
     * `lambda * c_d`, and publishes `PerHopContinueFlag`, `IssuedDraftCount`,
     * `CurrentDraftDepth`, and `ActiveVerifierRowCount` without host syncs.
     */
    LLAMINAR_SAMPLING_HD bool mtp2_after_draft_hop_device(
        int draft_slot,
        float confidence_q,
        int *control) noexcept
    {
        if (!control || control[kDeviceGenerationControlOk] == 0 ||
            draft_slot < 0 || draft_slot >= static_cast<int>(mtp2::kMaxDraftDepth))
        {
            return false;
        }
        // Pack Q15 confidence into the 8-word (16 x uint16) telemetry bank.
        const uint32_t u_slot = static_cast<uint32_t>(draft_slot);
        const uint32_t q_word_idx =
            static_cast<uint32_t>(kDeviceGenerationControlMtp2DraftConfQ0) + (u_slot >> 1u);
        const uint32_t q_shift = (u_slot & 1u) ? 16u : 0u;
        const uint32_t q15 = static_cast<uint32_t>(mtp2::packConfidenceQ15(confidence_q));
        const uint32_t prev_packed = static_cast<uint32_t>(control[q_word_idx]);
        control[q_word_idx] = static_cast<int32_t>(
            (prev_packed & ~(0xFFFFu << q_shift)) | (q15 << q_shift));

        if (control[kDeviceGenerationControlDepthPolicyMode] !=
            static_cast<int>(DeviceGenerationPolicyMode::Dynamic))
        {
            return true;
        }

        const uint32_t issued = u_slot + 1u;
        const uint32_t min_d = static_cast<uint32_t>(
            control[kDeviceGenerationControlMinimumDraftDepth] > 0
                ? control[kDeviceGenerationControlMinimumDraftDepth]
                : 1);
        const uint32_t max_d = static_cast<uint32_t>(
            control[kDeviceGenerationControlMaximumDraftDepth] > 0
                ? control[kDeviceGenerationControlMaximumDraftDepth]
                : 1);

        float survival = (draft_slot == 0)
            ? 1.0f
            : mtp2::wordToFloat(control[kDeviceGenerationControlMtp2SurvivalBits]);
        const float lambda =
            mtp2::wordToFloat(control[kDeviceGenerationControlMtp2LambdaBits]);
        const int mtp2_idx = resolve_device_generation_mtp2_policy_index(control);
        const float calibrated_p = mtp2::lookupGeneratedMTP2PAV(mtp2_idx, confidence_q);
        const float cut_us = mtp2::lookupGeneratedMTP2Cut(mtp2_idx, issued);
        const bool cont = mtp2::afterDraftHopScalar(
            issued, min_d, max_d, calibrated_p, lambda, cut_us, survival);

        control[kDeviceGenerationControlMtp2SurvivalBits] = mtp2::floatToWord(survival);
        control[kDeviceGenerationControlMtp2IssuedDraftCount] = static_cast<int>(issued);
        control[kDeviceGenerationControlMtp2PerHopContinueFlag] = cont ? 1 : 0;
        if (control[kDeviceGenerationControlMtp2PerHopStopEnabled] != 0)
        {
            // Advance selector to `issued + 1` when continuing so CUDA's per-slot
            // `IfDeviceSelectorAtLeast(slot + 1)` conditional node admits the next
            // draft slot; freeze at `issued` when stopping so all remaining slots
            // are skipped on device and verifier_preparation consumes exact `issued`.
            const uint32_t next_selector_raw = cont ? (issued + 1u) : issued;
            const uint32_t next_selector = next_selector_raw < min_d
                ? min_d
                : (next_selector_raw > max_d ? max_d : next_selector_raw);
            control[kDeviceGenerationControlCurrentDraftDepth] = static_cast<int>(next_selector);
            control[kDeviceGenerationControlActiveVerifierRowCount] = static_cast<int>(issued + 1u);
        }
        return cont;
    }

    /**
     * @brief Close exactly one forward-only model invocation without sampling.
     * @param control Canonical resident controller row ordered after model writes.
     * @return True on first completion or absorbing terminal replay.
     *
     * The model owns KV/GDN writes. This small terminal records their one-row
     * commit and consumes the pending condition. No token or response storage
     * is accessed, so stale sampler scratch cannot influence prefix restoration.
     */
    LLAMINAR_SAMPLING_HD bool complete_device_generation_forward(int *control)
    {
        if (!control || control[kDeviceGenerationControlOk] == 0)
            return false;
        if (control[kDeviceGenerationControlDepthPolicyMode] !=
                static_cast<int>(DeviceGenerationPolicyMode::ForwardOnly))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinaryTransition);
        if (control[kDeviceGenerationControlRequestComplete] != 0)
            return true;
        if (control[kDeviceGenerationControlNextLeadingCommittedOutputCount] != 1 ||
            control[kDeviceGenerationControlRemainingTokenCount] != 0 ||
            control[kDeviceGenerationControlResponseTokenCount] != 0 ||
            control[kDeviceGenerationControlTransactionCount] != 0 ||
            control[kDeviceGenerationControlPublishedStateCommitCount] != 0 ||
            control[kDeviceGenerationControlCurrentDraftDepth] != 0 ||
            control[kDeviceGenerationControlActiveVerifierRowCount] != 0)
            return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinaryTransition);
        control[kDeviceGenerationControlPublishedStateCommitCount] = 1;
        control[kDeviceGenerationControlTransactionCount] = 1;
        control[kDeviceGenerationControlNextLeadingCommittedOutputCount] = 0;
        control[kDeviceGenerationControlRequestComplete] = 1;
        return true;
    }

    /**
     * @brief Captured producer of an ordinary sample and its state-commit cost.
     *
     * PrefillLogits samples the already-computed prompt frontier without
     * consuming it again. DecodeLogits follows one ordinary forward consuming
     * the previously emitted condition token. Keeping those edges explicit
     * prevents a one-token request from advancing KV or a continuation from
     * emitting the prefill sample twice.
     */
    enum class OrdinaryGenerationSampleSource : int
    {
        PrefillLogits = 0,
        DecodeLogits = 1,
    };

    /**
     * @brief Borrowed live-sequence rows consumed by an ordinary generation parent.
     *
     * Every pointer names an existing arena row with one INT32 per request.
     * The descriptor owns no memory and carries no host copy of live token
     * counts or positions. Stream ownership belongs to IBackend's enqueue API,
     * not to this arithmetic/geometry contract.
     */
    struct OrdinaryGenerationFrontier
    {
        int32_t *cached_tokens = nullptr; ///< Live model position, not a response-count mirror.
        int32_t *next_condition_tokens = nullptr; ///< Last emitted condition, or -1 after forward-only consumption.
        int32_t *stopped_flags = nullptr; ///< Model stop state consumed by subsequent admission.
        int32_t *publication_ok_flags = nullptr; ///< First-failure validity of this live sequence publication.
        int request_capacity = 0; ///< Physical entries in each borrowed arena row.
        int context_capacity = 0; ///< Exact admitted KV/model position capacity.

        /** @return Whether the immutable view covers every admitted request. */
        LLAMINAR_SAMPLING_HD bool validFor(int requests) const
        {
            return requests > 0 && requests <= request_capacity && context_capacity > 0 &&
                   cached_tokens && next_condition_tokens && stopped_flags && publication_ok_flags;
        }

        /** @return Exact captured address/geometry identity, excluding live contents. */
        bool operator==(const OrdinaryGenerationFrontier &) const = default;
    };

    /**
     * @brief Borrowed request-admitted stop tokens, checked by the publisher itself.
     *
     * A zero stride shares one immutable policy row. A positive stride selects
     * independent request rows. Unused entries are -1; an empty policy needs no
     * allocation. This removes a separate stop-flag producer and its event edge.
     */
    struct OrdinaryGenerationStopTokens
    {
        const int32_t *tokens = nullptr; ///< Persistent device row, or CPU-owner row in unit tests.
        int count = 0; ///< Entries per row, including any -1 padding.
        int request_stride = 0; ///< INT32 entries between request rows; zero means shared.

        /** @return Whether the immutable row geometry can be safely traversed. */
        LLAMINAR_SAMPLING_HD bool valid() const
        {
            return count >= 0 && count <= kSpeculativeBatchMaxStopTokens &&
                   (count == 0 || tokens) &&
                   (request_stride == 0 || request_stride >= count);
        }

        /** @return One for a stop, zero otherwise, or -1 for malformed policy data. */
        LLAMINAR_SAMPLING_HD int evaluate(size_t request, int token) const
        {
            int stopped = 0;
            for (int index = 0; index < count; ++index)
            {
                const int candidate = tokens[request * request_stride + index];
                if (candidate < -1)
                    return -1; // Validate the entire row, even after a match.
                if (candidate >= 0 && candidate == token)
                    stopped = 1;
            }
            return stopped;
        }

        /** @return Exact policy binding, not a comparison of request data. */
        bool operator==(const OrdinaryGenerationStopTokens &) const = default;
    };

    /**
     * @brief Borrowed generated-token counts with one independent owner per request.
     *
     * The existing arena histogram is the authority used by repetition penalties.
     * A request's publication lane is its sole writer, so committing a token
     * requires neither atomics nor a vocabulary-wide scan. Padded row strides
     * are allowed, but different requests may never alias the same histogram.
     */
    struct OrdinaryGenerationHistory
    {
        int32_t *counts = nullptr; ///< Arena-owned INT32 counts, reset at request admission.
        int vocab_size = 0; ///< Legal sampled token range, independent of response capacity.
        int request_stride = 0; ///< INT32 entries between exclusively owned history rows.
        int request_capacity = 0; ///< Admitted physical row capacity, not active requests.

        /** @return Whether each request has a complete, non-overlapping vocabulary row. */
        LLAMINAR_SAMPLING_HD bool validFor(int requests) const
        {
            return counts && vocab_size > 0 && request_stride >= vocab_size &&
                   requests > 0 && requests <= request_capacity;
        }

        /** @return Exact captured storage identity; count contents remain device state. */
        bool operator==(const OrdinaryGenerationHistory &) const = default;
    };

    /**
     * @brief One complete response-and-sequence publication on its producer stream.
     *
     * The frontier borrows the existing logical-state allocation. It is not a
     * second owner or ledger. Its four rows may have a larger physical request
     * capacity than the active request count; control/response retain independent
     * strides. A valid publication always binds both response and live state.
     */
    struct OrdinaryGenerationPublication
    {
        int request_count = 0;
        int32_t *sampled_tokens = nullptr; ///< Sampler-owned scratch; publication only reads it.
        OrdinaryGenerationStopTokens stop_tokens;
        OrdinaryGenerationSampleSource source = OrdinaryGenerationSampleSource::PrefillLogits;
        int32_t *response_tokens = nullptr;
        int response_token_stride = 0;
        int *control = nullptr;
        int control_stride = 0;
        OrdinaryGenerationFrontier frontier;
        OrdinaryGenerationHistory history;

        /** @return Whether all immutable bindings describe a complete publication. */
        LLAMINAR_SAMPLING_HD bool valid() const
        {
            return request_count > 0 && sampled_tokens && stop_tokens.valid() &&
                   response_tokens && response_token_stride > 0 && control &&
                   control_stride >= kDeviceGenerationControlCount &&
                   frontier.validFor(request_count) &&
                   history.validFor(request_count) &&
                   (source == OrdinaryGenerationSampleSource::PrefillLogits ||
                    source == OrdinaryGenerationSampleSource::DecodeLogits);
        }

        /** @return Complete captured publication identity; device values remain replay inputs. */
        bool operator==(const OrdinaryGenerationPublication &) const = default;
    };

    /**
     * @brief Append one ordinary sample to the shared resident response ledger.
     *
     * One lane per request invokes this after the sampler and, for DecodeLogits,
     * its main forward. The same stream/event edge publishes the response and
     * committed-row count. A terminal request is absorbing: replay cannot append
     * a duplicate token. This is response publication, not a sampler or a KV
     * writer; those producers retain their own device-owned storage.
     *
     * @param sampled_token Device sampler's output, including an EOS token.
     * @param model_stopped Result of the admitted stop-token policy.
     * @param source Exact retained graph producer of this sample.
     * @param response_tokens Persistent response row owned by this controller.
     * @param response_capacity Physical number of INT32 slots in that row.
     * @param control Request-local row of kDeviceGenerationControlCount words.
     * @return Whether the transition is valid, including a terminal no-op.
     */
    LLAMINAR_SAMPLING_HD bool append_ordinary_sample_to_device_generation(
        int sampled_token,
        bool model_stopped,
        OrdinaryGenerationSampleSource source,
        int32_t *response_tokens,
        int response_capacity,
        int *control)
    {
        if (!control)
            return false;
        if (control[kDeviceGenerationControlOk] == 0)
            return false; // Preserve the first fatal result on a later replay.
        if (control[kDeviceGenerationControlDepthPolicyMode] !=
                static_cast<int>(DeviceGenerationPolicyMode::Ordinary) ||
            control[kDeviceGenerationControlCurrentDraftDepth] != 0 ||
            control[kDeviceGenerationControlActiveVerifierRowCount] != 0)
        {
            return fail_device_generation_control(
                control, DeviceGenerationError::InvalidOrdinaryTransition);
        }
        if (control[kDeviceGenerationControlRequestComplete] != 0)
            return true;

        const int count = control[kDeviceGenerationControlResponseTokenCount];
        const int remaining = control[kDeviceGenerationControlRemainingTokenCount];
        const int transactions = control[kDeviceGenerationControlTransactionCount];
        const int published = control[kDeviceGenerationControlPublishedStateCommitCount];
        const int leading = control[kDeviceGenerationControlNextLeadingCommittedOutputCount];
        const bool from_prefill = source == OrdinaryGenerationSampleSource::PrefillLogits;
        const bool from_decode = source == OrdinaryGenerationSampleSource::DecodeLogits;
        // Only admission with an un-emitted frontier can sample prefill logits.
        // Every following sample consumes exactly one pending condition row.
        const bool legal_source = from_prefill
            ? transactions == 0 && leading == 0
            : from_decode && leading == 1;
        if (!legal_source || count < 0 || transactions != count ||
            published < 0 || published > count || count - published > 1)
        {
            return fail_device_generation_control(
                control, DeviceGenerationError::InvalidOrdinaryTransition);
        }
        if (!response_tokens || response_capacity <= 0 || sampled_token < 0)
        {
            return fail_device_generation_control(
                control, DeviceGenerationError::InvalidOrdinarySample);
        }
        if (remaining <= 0)
            return fail_device_generation_control(
                control, DeviceGenerationError::ResponseBudgetExceeded);
        // Subtraction avoids overflow for a malformed INT_MAX-sized ledger.
        if (count >= response_capacity || remaining > response_capacity - count)
            return fail_device_generation_control(
                control, DeviceGenerationError::ResponseCapacityExceeded);

        response_tokens[count] = sampled_token;
        control[kDeviceGenerationControlResponseTokenCount] = count + 1;
        control[kDeviceGenerationControlRemainingTokenCount] = remaining - 1;
        control[kDeviceGenerationControlTransactionCount] = transactions + 1;
        control[kDeviceGenerationControlPublishedStateCommitCount] =
            published + (from_decode ? 1 : 0);
        control[kDeviceGenerationControlNextLeadingCommittedOutputCount] = 1;
        control[kDeviceGenerationControlModelStopped] = model_stopped ? 1 : 0;
        control[kDeviceGenerationControlRequestComplete] =
            model_stopped || remaining == 1 ? 1 : 0;
        control[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 1;
        return true;
    }

    /**
     * @brief Commit one ordinary request's response and live continuation together.
     *
     * One GPU lane (or one CPU owner) calls this after its forward and sampler.
     * Every fallible check precedes the response append and frontier mutation.
     * On failure the controller preserves its first diagnostic and invalidates
     * the frontier; cached position and next-token bytes are not partially
     * advanced. Terminal replay is absorbing, including poisoned sampler bytes.
     *
     * ForwardOnly consumes a previously emitted condition without reading any
     * sampler output. It clears that condition, leaving the newly computed
     * logits as the next legal sampling frontier. PrefillLogits consumes no KV
     * row; DecodeLogits consumes exactly one. No host state reconstructs either
     * transition, and no speculative acceptance fields represent ordinary work.
     *
     * @param publication Immutable, complete persistent buffer view.
     * @param request Independent row owned exclusively by this caller.
     * @return True for a committed or absorbing terminal transition.
     */
    LLAMINAR_SAMPLING_HD bool publish_ordinary_generation_request(
        const OrdinaryGenerationPublication &publication, size_t request)
    {
        if (!publication.valid() || request >= static_cast<size_t>(publication.request_count))
            return false;
        int *const control = publication.control + request * publication.control_stride;
        const auto &frontier = publication.frontier;
        if (control[kDeviceGenerationControlOk] == 0)
            return false;
        if (control[kDeviceGenerationControlRequestComplete] != 0)
            return true;

        const int position = frontier.cached_tokens[request];
        const bool decode = publication.source == OrdinaryGenerationSampleSource::DecodeLogits;
        // Subtract before incrementing: malformed INT_MAX positions cannot wrap.
        // A scalar producer may already write directly into the next-token row.
        // The control ledger, not their pre-publication contents, owns whether
        // a condition was consumed. This permits reuse without staging copies.
        if (frontier.publication_ok_flags[request] != 1 ||
            position < 0 || position > frontier.context_capacity ||
            (decode && position == frontier.context_capacity))
        {
            frontier.publication_ok_flags[request] = 0;
            return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinaryTransition);
        }
        if (control[kDeviceGenerationControlDepthPolicyMode] ==
            static_cast<int>(DeviceGenerationPolicyMode::ForwardOnly))
        {
            if (!decode || !complete_device_generation_forward(control))
            {
                frontier.publication_ok_flags[request] = 0;
                return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinaryTransition);
            }
            frontier.cached_tokens[request] = position + 1;
            frontier.next_condition_tokens[request] = -1;
            return true;
        }

        const int sampled = publication.sampled_tokens[request];
        const auto &history = publication.history;
        // Validate before indexing, and before committing any visible response
        // or frontier. A corrupt count must not overflow or leave a response
        // that its subsequent penalty consumer cannot account for.
        if (sampled < 0 || sampled >= history.vocab_size)
        {
            frontier.publication_ok_flags[request] = 0;
            return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinarySample);
        }
        int32_t *const count = history.counts + request * history.request_stride + sampled;
        if (!TokenPenaltyHistory::canIncrement(*count))
        {
            frontier.publication_ok_flags[request] = 0;
            return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinarySample);
        }
        const int stopped = publication.stop_tokens.evaluate(request, sampled);
        if (stopped < 0)
        {
            frontier.publication_ok_flags[request] = 0;
            return fail_device_generation_control(control, DeviceGenerationError::InvalidOrdinarySample);
        }
        if (!append_ordinary_sample_to_device_generation(
                sampled, stopped != 0, publication.source,
                publication.response_tokens + request * publication.response_token_stride,
                publication.response_token_stride, control))
        {
            frontier.publication_ok_flags[request] = 0;
            return false;
        }
        // EOS is an emitted token too. Terminal replay returned above and
        // forward-only consumption emits nothing, so neither can double count.
        ++*count;
        frontier.cached_tokens[request] = position + (decode ? 1 : 0);
        frontier.next_condition_tokens[request] = sampled;
        frontier.stopped_flags[request] = stopped;
        return true;
    }

    /**
     * @brief Publish the maximum serial-visible row count for the next verifier.
     *
     * The verifier reducer already accepts a device pointer for its commit
     * boundary.  This transition combines the response budget with the current
     * device-owned maintenance boundary before any verifier output is reduced.
     * A completed request publishes zero, allowing a graph-owned conditional or
     * no-op admission kernel to suppress later work without a host poll.
     *
     * @param verifier_row_capacity Static verifier graph row capacity.
     * @param maintenance_rows_remaining Device MoE maintenance boundary.  Values
     *        <= 0 are invalid because maintenance must run before another
     *        serial-visible transaction is admitted.
     * @param control Mutable generation controller row.
     * @return Published commit budget, or zero when the request is complete or
     *         invalid.
     */
    LLAMINAR_SAMPLING_HD int prepare_device_generation_transaction_budget(
        int verifier_row_capacity,
        int maintenance_rows_remaining,
        int *control)
    {
        if (!control || verifier_row_capacity <= 0 ||
            maintenance_rows_remaining <= 0)
        {
            if (control)
            {
                fail_device_generation_control(
                    control, DeviceGenerationError::InvalidController);
            }
            return 0;
        }
        if (control[kDeviceGenerationControlOk] == 0 ||
            control[kDeviceGenerationControlRequestComplete] != 0)
        {
            control[kDeviceGenerationControlTransactionCommitBudget] = 0;
            return 0;
        }

        const int remaining =
            control[kDeviceGenerationControlRemainingTokenCount];
        if (remaining <= 0)
        {
            control[kDeviceGenerationControlRequestComplete] = 1;
            control[kDeviceGenerationControlTransactionCommitBudget] = 0;
            return 0;
        }

        const int active_verifier_rows =
            control[kDeviceGenerationControlActiveVerifierRowCount];
        if (active_verifier_rows <= 1 ||
            active_verifier_rows > verifier_row_capacity)
        {
            fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidDepthSelector);
            return 0;
        }

        int budget = remaining < active_verifier_rows
                         ? remaining
                         : active_verifier_rows;
        budget = budget < maintenance_rows_remaining
                     ? budget
                     : maintenance_rows_remaining;
        control[kDeviceGenerationControlTransactionCommitBudget] = budget;
        return budget;
    }

    /**
     * @brief Compare one integer ratio with a PPM threshold without division.
     */
    LLAMINAR_SAMPLING_HD bool device_generation_rate_at_least(
        int numerator,
        int denominator,
        int threshold_ppm)
    {
        if (numerator < 0 || denominator <= 0 ||
            threshold_ppm < 0 ||
            threshold_ppm > DeviceGenerationPolicy::kRateScale)
        {
            return false;
        }
        return static_cast<int64_t>(numerator) *
                   DeviceGenerationPolicy::kRateScale >=
               static_cast<int64_t>(denominator) * threshold_ppm;
    }

    /** @brief Load the five actual device-owned comparison words.
     * @param control Canonical resident row, whose signed words are validated by caller.
     * @return A temporary arithmetic view, never a host model-state mirror.
     */
    LLAMINAR_DEPTH_CONTROL_HD MTPReversibleProposalState device_generation_utility_state(const int *control)
    {
        return {static_cast<MTPReversibleProposalPhase>(control[kDeviceGenerationControlDepthUtilityPhase]),
            static_cast<uint32_t>(control[kDeviceGenerationControlDepthUtilityReferenceDepth]),
            static_cast<uint32_t>(control[kDeviceGenerationControlDepthUtilityReferenceRuns]),
            static_cast<uint32_t>(control[kDeviceGenerationControlDepthUtilityReferenceVerifiedProgress]),
            static_cast<uint32_t>(control[kDeviceGenerationControlDepthUtilityWindowEmitted])};
    }

    /** @brief Publish one successful gate transition and its actual event exactly once.
     * @param state Validated result, representable by signed controller words.
     * @param action Actual typed gate event, not a proposed or inferred event.
     * @param control Sole resident controller; no word changes on a failed bound.
     * @return Whether the state and event fit the existing controller ABI.
     */
    LLAMINAR_DEPTH_CONTROL_HD bool publish_device_generation_utility_state(
        const MTPReversibleProposalState &state, MTPReversibleProposalAction action, int *control)
    {
        if (state.reference_depth > INT32_MAX || state.reference_runs > INT32_MAX ||
            state.reference_verified_progress > INT32_MAX || state.window_emitted > INT32_MAX)
            return false;
        const int counter = action == MTPReversibleProposalAction::ProbeStarted ? kDeviceGenerationControlDepthUtilityProbes
            : action == MTPReversibleProposalAction::ProbeKept ? kDeviceGenerationControlDepthUtilityKeeps
            : action == MTPReversibleProposalAction::ProbeReturned ? kDeviceGenerationControlDepthUtilityReturns : -1;
        if (counter >= 0 && (control[counter] < 0 || control[counter] == INT32_MAX))
            return false;
        control[kDeviceGenerationControlDepthUtilityPhase] = static_cast<int>(state.phase);
        control[kDeviceGenerationControlDepthUtilityReferenceDepth] = static_cast<int>(state.reference_depth);
        control[kDeviceGenerationControlDepthUtilityReferenceRuns] = static_cast<int>(state.reference_runs);
        control[kDeviceGenerationControlDepthUtilityReferenceVerifiedProgress] = static_cast<int>(state.reference_verified_progress);
        control[kDeviceGenerationControlDepthUtilityWindowEmitted] = static_cast<int>(state.window_emitted);
        if (counter >= 0) ++control[counter];
        return true;
    }

    /**
     * @brief Check the mode-exclusive existing history pair and gate before writes.
     * @param control Authoritative resident row; no observation is appended here.
     * @param current Actual selector. @param minimum Admitted lower bound.
     * @param maximum Admitted upper bound. @param required Existing confirmation count.
     * @param minimum_samples Actual gate comparison minimum.
     * @return False for poison, unknown phase, Pending history or impossible prior Y.
     *
     * On measured Dynamic only, word39/LastRecommendedDepth owns confirmation
     * target and word26/PromotionStreak owns completed disjoint windows. Legacy
     * paths retain their original meanings. These are not a second controller
     * bank and never borrow the failed-target reference's five words.
     */
    LLAMINAR_DEPTH_CONTROL_HD bool valid_device_generation_measured_confirmation(
        const int *control, int current, int minimum, int maximum,
        int required, int minimum_samples)
    {
        if (!control || required <= 0 || minimum_samples <= 0 ||
            control[kDeviceGenerationControlDepthLastRecommendedDepth] < 0 ||
            control[kDeviceGenerationControlDepthPromotionStreak] < 0 ||
            control[kDeviceGenerationControlDepthWindowVerifierRuns] < 0)
            return false;
        for (int word = kDeviceGenerationControlDepthUtilityPhase;
             word <= kDeviceGenerationControlDepthUtilityWindowEmitted; ++word)
            if (control[word] < 0) return false;
        const auto state = device_generation_utility_state(control);
        const MTPProposalConfirmation confirmation{
            static_cast<uint32_t>(control[kDeviceGenerationControlDepthLastRecommendedDepth]),
            static_cast<uint32_t>(control[kDeviceGenerationControlDepthPromotionStreak])};
        if (!validMTPProposalConfirmation(confirmation, static_cast<uint32_t>(current),
                static_cast<uint32_t>(minimum), static_cast<uint32_t>(maximum),
                static_cast<uint32_t>(required), state.phase == MTPReversibleProposalPhase::ProbePending))
            return false;
        const MTPReversibleProposalPolicy policy{.mode = MTPReversibleProposalMode::Dynamic,
            .minimum_depth = static_cast<uint32_t>(minimum), .maximum_depth = static_cast<uint32_t>(maximum),
            .minimum_samples = static_cast<uint32_t>(minimum_samples)};
        const uint32_t runs = static_cast<uint32_t>(control[kDeviceGenerationControlDepthWindowVerifierRuns]);
        return validMTPReversibleProposalState(state, policy, static_cast<uint32_t>(current)) &&
            state.window_emitted >= runs && static_cast<uint64_t>(state.window_emitted) <=
                static_cast<uint64_t>(runs) * (static_cast<uint32_t>(current) + 1);
    }

    /**
     * @brief Publish only the validated measured-path confirmation projection.
     * @param confirmation Typed next target/count, already checked against policy.
     * @param control Sole resident row; existing ordinals and108-word ABI unchanged.
     * @return False without writes if the typed projection cannot fit signed words.
     */
    LLAMINAR_DEPTH_CONTROL_HD bool publish_device_generation_measured_confirmation(
        const MTPProposalConfirmation &confirmation, int *control)
    {
        if (!control || confirmation.target_depth > INT32_MAX || confirmation.completed_windows > INT32_MAX)
            return false;
        control[kDeviceGenerationControlDepthLastRecommendedDepth] = static_cast<int>(confirmation.target_depth);
        control[kDeviceGenerationControlDepthPromotionStreak] = static_cast<int>(confirmation.completed_windows);
        return true;
    }

    /** @brief Consume exactly the real controller's R/A/Z/F window.
     * @param control Sole resident row; utility Y is consumed by the shared gate.
     */
    LLAMINAR_DEPTH_CONTROL_HD void consume_device_generation_depth_window(int *control)
    {
        for (int i = kDeviceGenerationControlDepthWindowVerifierRuns;
             i <= kDeviceGenerationControlDepthWindowAcceptedPrefixSum; ++i) control[i] = 0;
    }

    /** @brief Apply one actual selector change without inventing a second parent.
     * @param next Depth selected by the actual parent plus reversible gate.
     * @param current Selector used for the just-committed transaction.
     * @param control Sole resident selector and reporting bank.
     */
    LLAMINAR_DEPTH_CONTROL_HD void apply_device_generation_depth_change(int next, int current, int *control)
    {
        if (next == current) return;
        control[kDeviceGenerationControlCurrentDraftDepth] = next;
        control[kDeviceGenerationControlActiveVerifierRowCount] = next + 1;
        control[kDeviceGenerationControlDepthStepsSinceChange] = 0;
        ++control[kDeviceGenerationControlDepthUpdates];
        if (next > current) ++control[kDeviceGenerationControlDepthPromotions];
        else ++control[kDeviceGenerationControlDepthDemotions];
    }

    /**
     * @brief Validate the existing eligible bank before any append can mutate it.
     * @param current Positive current depth shared by all observations in this window.
     * @param accepted_prefix Validated next eligible prefix, within the current depth.
     * @param control Sole canonical row; this helper performs no writes.
     * @return Whether prior counts are possible and every next increment fits.
     *
     * R/A/Z/F must describe one integer prefix population, not merely individually
     * bounded words. Checked widened arithmetic proves attempted=R*depth,
     * accepted+rejected=attempted, prefixSum=accepted, and the nonzero/nonfull
     * interior bounds. A rollback cannot belong to a full prefix. Valid R below
     * INT32_MAX also reserves one increment for rollback/full/zero counts. Keep
     * these temporary scalar checks before learned-scope/gate temporaries become
     * live; no array, model state, cost profile, allocation or transfer is used.
     */
    LLAMINAR_DEPTH_CONTROL_HD bool valid_device_generation_prior_depth_window(
        int current, int accepted_prefix, const int *control)
    {
        if (!control || current <= 0 || current > DeviceGenerationPolicy::kMaximumSupportedDraftDepth ||
            accepted_prefix < 0 || accepted_prefix > current)
            return false;
        for (int word = kDeviceGenerationControlDepthWindowVerifierRuns;
             word <= kDeviceGenerationControlDepthWindowAcceptedPrefixSum; ++word)
            if (control[word] < 0) return false;
        if (control[kDeviceGenerationControlDepthStepsSinceChange] < 0 ||
            control[kDeviceGenerationControlDepthStepsSinceChange] == INT32_MAX ||
            control[kDeviceGenerationControlDepthWindowVerifierRuns] == INT32_MAX)
            return false;
        const int64_t runs = control[kDeviceGenerationControlDepthWindowVerifierRuns];
        const int64_t accepted = control[kDeviceGenerationControlDepthWindowAcceptedTokens];
        const int64_t full = control[kDeviceGenerationControlDepthWindowFullAccepts];
        const int64_t zero = control[kDeviceGenerationControlDepthWindowZeroAccepts];
        if (control[kDeviceGenerationControlDepthWindowAttemptedTokens] != runs * current ||
            accepted + control[kDeviceGenerationControlDepthWindowRejectedTokens] !=
                control[kDeviceGenerationControlDepthWindowAttemptedTokens] ||
            control[kDeviceGenerationControlDepthWindowAcceptedPrefixSum] != accepted ||
            full + zero > runs ||
            control[kDeviceGenerationControlDepthWindowRollbacks] > runs - full)
            return false;
        const int64_t interior = runs - full - zero;
        const int64_t interior_accepted = accepted - full * current;
        if ((current == 1 && (interior != 0 || accepted != full)) ||
            (current > 1 && (interior_accepted < interior ||
                interior_accepted > (current - 1) * interior)))
            return false;
        return control[kDeviceGenerationControlDepthWindowAttemptedTokens] <= INT32_MAX - current &&
            accepted <= INT32_MAX - accepted_prefix &&
            control[kDeviceGenerationControlDepthWindowRejectedTokens] <= INT32_MAX - (current - accepted_prefix) &&
            control[kDeviceGenerationControlDepthWindowAcceptedPrefixSum] <= INT32_MAX - accepted_prefix;
    }

    /**
     * @brief Record one verifier outcome and publish the next device depth.
     *
     * The transition intentionally uses only integer counters. Fixed mode does
     * no adaptive bookkeeping. Observe mode evaluates the same windows and
     * records `LastRecommendedDepth` while retaining the active selector.
     * On a measured scope Dynamic ranks every admitted depth using exact
     * same-exposure prefix bounds and runs actual reversible trials in either
     * direction after admitted same-target confirmation across disjoint completed
     * windows. Word39/26 project that target/streak only on this measured path;
     * other scopes retain their declared learned/generic history meanings.
     * Pending completion precedes the parent/cooldown and
     * remains sole comparison owner until its minimum target sample completes.
     * Complete policy state remains in this row and is consumed by the next
     * native SWITCH iteration without host polling.
     * @param accepted_prefix Actual accepted speculative prefix at the active depth.
     * @param rollback Actual response transaction rollback observation.
     * @param budget_limited Excludes clipped transactions from eligible evidence.
     * @param control Sole mutable generation-controller row.
     * @param publication Actual validated output/state publication at this commit.
     * @return False after terminally invalidating a malformed controller.
     */
    // Keep the resident controller in its caller: an outlined GPU helper must
    // preserve callee-saved registers, which can spill even when its arithmetic
    // fits in registers. This changes no validation or integer reduction order.
    LLAMINAR_DEPTH_CONTROL_HD bool record_device_generation_depth_observation(
        int accepted_prefix,
        bool rollback,
        bool budget_limited,
        int *control,
        const MTPPublicationWitness &publication)
    {
        if (!control || control[kDeviceGenerationControlOk] == 0)
            return false;

        const int mode = control[kDeviceGenerationControlDepthPolicyMode];
        const int current =
            control[kDeviceGenerationControlCurrentDraftDepth];
        const int minimum =
            control[kDeviceGenerationControlMinimumDraftDepth];
        const int maximum =
            control[kDeviceGenerationControlMaximumDraftDepth];
        if (current < minimum || current > maximum || minimum <= 0 ||
            maximum > DeviceGenerationPolicy::kMaximumSupportedDraftDepth ||
            (mode != static_cast<int>(DeviceGenerationPolicyMode::Fixed) &&
             mode != static_cast<int>(DeviceGenerationPolicyMode::Observe) &&
             mode != static_cast<int>(DeviceGenerationPolicyMode::Dynamic)))
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidDepthPolicy);
        }
        if (!publication.valid() || publication.newlyEmittedTokens() !=
                static_cast<uint32_t>(control[kDeviceGenerationControlLastTransactionEmittedTokenCount]))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidCompactOutcome);
        if (mode == static_cast<int>(DeviceGenerationPolicyMode::Fixed) ||
            budget_limited || publication.modelStopped())
        {
            return true;
        }

        if (accepted_prefix < 0 || accepted_prefix > current)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidVerifierCounts);
        }

        // This exact publication identity establishes the population to which
        // prefix truncation bounds apply. Stops and clipped work were excluded
        // above; physical output/cost accounting still includes those outcomes.
        if (publication.publishedStateTokens() != static_cast<uint32_t>(accepted_prefix + 1))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidVerifierCounts);

        // Track 105 & 106 unified update: record exact 32B prefix histogram and
        // update online ratio-of-EMAs renewal rate lambda = EMA(L)/EMA(T).
        const int mtp2_issued = control[kDeviceGenerationControlMtp2IssuedDraftCount];
        const int played_depth = (mtp2_issued > 0 && mtp2_issued <= maximum) ? mtp2_issued : current;
        mtp2::MTPPrefixHistogram32B::record(
            control + kDeviceGenerationControlMtp2PrefixHist0,
            static_cast<uint32_t>(accepted_prefix));
        {
            const int mtp2_idx = resolve_device_generation_mtp2_policy_index(control);
            const float cost_us = mtp2::lookupGeneratedMTP2TransactionCostUs(
                mtp2_idx, static_cast<uint32_t>(played_depth));
            const float ema_eta = mtp2::lookupGeneratedMTP2EmaEta(mtp2_idx);
            if (cost_us > 0.0f)
            {
                float ema_l = mtp2::wordToFloat(control[kDeviceGenerationControlMtp2EmaLBits]);
                float ema_t = mtp2::wordToFloat(control[kDeviceGenerationControlMtp2EmaTBits]);
                const float new_lambda = mtp2::updateRenewalRateEMA(
                    ema_l, ema_t,
                    static_cast<float>(accepted_prefix + 1),
                    cost_us, ema_eta);
                control[kDeviceGenerationControlMtp2EmaLBits] = mtp2::floatToWord(ema_l);
                control[kDeviceGenerationControlMtp2EmaTBits] = mtp2::floatToWord(ema_t);
                if (new_lambda > 0.0f)
                    control[kDeviceGenerationControlMtp2LambdaBits] = mtp2::floatToWord(new_lambda);
            }
        }
        // Reset per-hop transaction state for the upcoming transaction.
        control[kDeviceGenerationControlMtp2SurvivalBits] = mtp2::floatToWord(1.0f);
        control[kDeviceGenerationControlMtp2PerHopContinueFlag] = 1;
        control[kDeviceGenerationControlMtp2IssuedDraftCount] = 0;

        // When per-hop Dynamic MTP 2.0 drove this transaction, record window
        // stats and keep CurrentDraftDepth at the admitted envelope cap so the
        // next transaction starts cleanly from hop 0 without legacy heuristics.
        if (mode == static_cast<int>(DeviceGenerationPolicyMode::Dynamic) &&
            control[kDeviceGenerationControlMtp2PerHopStopEnabled] != 0 &&
            mtp2_issued > 0)
        {
            ++control[kDeviceGenerationControlDepthWindowVerifierRuns];
            control[kDeviceGenerationControlDepthWindowAttemptedTokens] += played_depth;
            control[kDeviceGenerationControlDepthWindowAcceptedTokens] += accepted_prefix;
            control[kDeviceGenerationControlDepthWindowRejectedTokens] += played_depth - accepted_prefix;
            control[kDeviceGenerationControlDepthWindowAcceptedPrefixSum] += accepted_prefix;
            control[kDeviceGenerationControlDepthWindowRollbacks] += rollback ? 1 : 0;
            control[kDeviceGenerationControlDepthWindowFullAccepts] += (accepted_prefix == played_depth) ? 1 : 0;
            control[kDeviceGenerationControlDepthWindowZeroAccepts] += (accepted_prefix == 0) ? 1 : 0;
            ++control[kDeviceGenerationControlDepthEvaluatedWindows];
            control[kDeviceGenerationControlDepthLastRecommendedDepth] = played_depth;
            control[kDeviceGenerationControlCurrentDraftDepth] = maximum;
            control[kDeviceGenerationControlActiveVerifierRowCount] = maximum + 1;
            return true;
        }

        if (!valid_device_generation_prior_depth_window(current, accepted_prefix, control))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
        // The complete scope and learned temporaries die before any five-word
        // gate view is loaded, preventing overlapping large GPU live ranges.
        MTPDepthCostProfileKind cost_kind = MTPDepthCostProfileKind::None;
        bool learned_matched = false;
        int learned_delta = 0;
        {
            const MTPLearnedDepthPolicyContext learned_context{
                .enabled = control[kDeviceGenerationControlLearnedDepthEnabled] != 0,
                .backend = static_cast<MTPDepthPolicyBackend>(control[kDeviceGenerationControlLearnedDepthBackend]),
                .model_class = static_cast<MTPDepthPolicyModelClass>(control[kDeviceGenerationControlLearnedDepthModelClass]),
                .verify_mode = static_cast<MTPVerifyMode>(control[kDeviceGenerationControlLearnedDepthVerifyMode]),
                .scope = {
                    .verifier_width_policy = static_cast<MTPVerifierPhysicalWidthPolicy>(control[kDeviceGenerationControlLearnedScopeWidthPolicy]),
                    .tp_width = control[kDeviceGenerationControlLearnedScopeTPWidth],
                    .pp_stages = control[kDeviceGenerationControlLearnedScopePPStages],
                    .retained_depth = control[kDeviceGenerationControlLearnedScopeRetainedDepth],
                    .hidden_dim = control[kDeviceGenerationControlLearnedScopeHiddenDim],
                    .main_layers = control[kDeviceGenerationControlLearnedScopeMainLayers],
                    .expert_count = control[kDeviceGenerationControlLearnedScopeExpertCount],
                    .experts_per_token = control[kDeviceGenerationControlLearnedScopeExpertsPerToken],
                    .compute_capability_major = control[kDeviceGenerationControlLearnedScopeComputeCapabilityMajor],
                    .compute_capability_minor = control[kDeviceGenerationControlLearnedScopeComputeCapabilityMinor],
                }};
            if (mode == static_cast<int>(DeviceGenerationPolicyMode::Dynamic))
                cost_kind = resolveMTPDepthCostProfile(learned_context).kind;
            if (cost_kind != MTPDepthCostProfileKind::None)
            {
                if (!learned_context.valid())
                    return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            }
            else
            {
                const auto evaluated = evaluateMTPLearnedDepthPolicy(learned_context, current,
                    {.attempted = static_cast<uint64_t>(control[kDeviceGenerationControlDepthWindowAttemptedTokens]) + static_cast<uint32_t>(current),
                     .accepted = static_cast<uint64_t>(control[kDeviceGenerationControlDepthWindowAcceptedTokens]) + static_cast<uint32_t>(accepted_prefix),
                     .runs = static_cast<uint64_t>(control[kDeviceGenerationControlDepthWindowVerifierRuns]) + 1,
                     .zero_accepts = static_cast<uint64_t>(control[kDeviceGenerationControlDepthWindowZeroAccepts]) + (accepted_prefix == 0 ? 1 : 0),
                     .full_accepts = static_cast<uint64_t>(control[kDeviceGenerationControlDepthWindowFullAccepts]) + (accepted_prefix == current ? 1 : 0)});
                if (!evaluated.valid)
                    return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
                learned_matched = evaluated.match.matched;
                learned_delta = evaluated.match.depth_delta;
            }
        }
        // Validate scoped history and Pending before any adaptive counter or
        // confirmation mutation. Legacy evaluation above sees the exact proposed
        // append, so its arithmetic/ordering is unchanged without early writes.
        if (cost_kind != MTPDepthCostProfileKind::None &&
            !valid_device_generation_measured_confirmation(control, current, minimum, maximum,
                control[kDeviceGenerationControlDepthPromoteConsecutiveWindows],
                control[kDeviceGenerationControlDepthMinimumSamples]))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
        ++control[kDeviceGenerationControlDepthWindowVerifierRuns];
        control[kDeviceGenerationControlDepthWindowAttemptedTokens] += current;
        control[kDeviceGenerationControlDepthWindowAcceptedTokens] +=
            accepted_prefix;
        control[kDeviceGenerationControlDepthWindowRejectedTokens] +=
            current - accepted_prefix;
        control[kDeviceGenerationControlDepthWindowAcceptedPrefixSum] +=
            accepted_prefix;
        control[kDeviceGenerationControlDepthWindowRollbacks] +=
            rollback ? 1 : 0;
        control[kDeviceGenerationControlDepthWindowFullAccepts] +=
            accepted_prefix == current ? 1 : 0;
        control[kDeviceGenerationControlDepthWindowZeroAccepts] +=
            accepted_prefix == 0 ? 1 : 0;
        ++control[kDeviceGenerationControlDepthStepsSinceChange];

        const int verifier_runs =
            control[kDeviceGenerationControlDepthWindowVerifierRuns];
        const MTPDepthCostProfile cost_profile{cost_kind};
        if (cost_profile.active())
        {
            for (int i = kDeviceGenerationControlDepthUtilityPhase; i <= kDeviceGenerationControlDepthUtilityWindowEmitted; ++i)
                if (control[i] < 0) return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            auto state = device_generation_utility_state(control);
            const auto previous_runs = static_cast<uint32_t>(verifier_runs - 1);
            if (state.window_emitted < previous_runs || static_cast<uint64_t>(state.window_emitted) >
                static_cast<uint64_t>(previous_runs) * (current + 1))
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            const uint64_t verified = static_cast<uint64_t>(verifier_runs) +
                static_cast<uint32_t>(control[kDeviceGenerationControlDepthWindowAcceptedTokens]);
            if (verified > UINT32_MAX)
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            const MTPReversibleProposalPolicy policy{
                .mode = MTPReversibleProposalMode::Dynamic, .minimum_depth = static_cast<uint32_t>(minimum),
                .maximum_depth = static_cast<uint32_t>(maximum),
                .minimum_samples = static_cast<uint32_t>(control[kDeviceGenerationControlDepthMinimumSamples])};
            MTPReversibleProposalInput input{
                .executed_depth = static_cast<uint32_t>(current), .window_runs = static_cast<uint32_t>(verifier_runs),
                .newly_emitted_tokens = publication.newlyEmittedTokens(), .eligible = true,
                .verified_progress = {.states = static_cast<uint32_t>(verified)}};
            const auto appended = appendMTPReversibleProposalEmission(policy, state, input);
            if (!appended.valid()) return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            MTPProposalConfirmation confirmation{
                static_cast<uint32_t>(control[kDeviceGenerationControlDepthLastRecommendedDepth]),
                static_cast<uint32_t>(control[kDeviceGenerationControlDepthPromotionStreak])};
            bool awaiting_confirmation = false;
            if (state.phase != MTPReversibleProposalPhase::ProbePending)
            {
                const int minimum_samples = control[kDeviceGenerationControlDepthMinimumSamples];
                const int required_samples = control[kDeviceGenerationControlDepthWindowSize] > minimum_samples
                    ? control[kDeviceGenerationControlDepthWindowSize] : minimum_samples;
                const bool cooldown_complete = control[kDeviceGenerationControlDepthStepsSinceChange] >=
                    control[kDeviceGenerationControlDepthCooldownSteps];
                input.parent_target = static_cast<uint32_t>(current);
                input.proposal_origin = MTPDepthProposalOrigin::Hold;
                if (cooldown_complete && verifier_runs >= minimum_samples)
                {
                    MTPRejectedVerifiedComparison rejected;
                    if (state.phase == MTPReversibleProposalPhase::RejectedComparison)
                        rejected = {.kind = MTPRejectedVerifiedComparisonKind::RejectedTarget,
                            .target_depth = state.reference_depth, .reference_runs = state.reference_runs,
                            .reference_verified_progress = state.reference_verified_progress};
                    const auto proposal = selectMTPSurvivalDepthProposal(
                        {.scope = MTPPrefixEvidenceScope::NonStoppedUnclippedVerifiedState,
                         .depth = static_cast<uint32_t>(current), .runs = static_cast<uint32_t>(verifier_runs),
                         .accepted = static_cast<uint32_t>(control[kDeviceGenerationControlDepthWindowAcceptedTokens]),
                         .zero = static_cast<uint32_t>(control[kDeviceGenerationControlDepthWindowZeroAccepts]),
                         .full = static_cast<uint32_t>(control[kDeviceGenerationControlDepthWindowFullAccepts])},
                        static_cast<uint32_t>(minimum), static_cast<uint32_t>(maximum), cost_profile, rejected);
                    if (!proposal.valid())
                        return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
                    input.parent_target = proposal.target_depth;
                    input.proposal_origin = proposal.kind == MTPSurvivalProposalKind::SupportedProbe
                        ? MTPDepthProposalOrigin::SupportedScore
                        : proposal.kind == MTPSurvivalProposalKind::UnresolvedProbe
                            ? MTPDepthProposalOrigin::UnresolvedScore : MTPDepthProposalOrigin::Hold;
                }
                if (verifier_runs < required_samples && input.parent_target == static_cast<uint32_t>(current))
                {
                    if (!publish_device_generation_utility_state(state, appended.action, control))
                        return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
                    return true;
                }
                const auto confirmed = confirmMTPSurvivalProposal(confirmation,
                    static_cast<uint32_t>(current), static_cast<uint32_t>(minimum),
                    static_cast<uint32_t>(maximum),
                    static_cast<uint32_t>(control[kDeviceGenerationControlDepthPromoteConsecutiveWindows]),
                    input.parent_target);
                if (!confirmed.valid())
                    return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
                confirmation = confirmed.next;
                awaiting_confirmation = confirmed.action == MTPProposalConfirmationAction::AwaitingConfirmation;
                if (awaiting_confirmation)
                {
                    // The gate's Hold consumes this real Y/window exactly once
                    // and preserves any failed-target sample; it does not own
                    // the separate pending recommendation or reset cooldown.
                    input.parent_target = static_cast<uint32_t>(current);
                    input.proposal_origin = MTPDepthProposalOrigin::Hold;
                }
            }
            // Pending owns its actual minimum-size comparison before any new
            // action, even during cooldown. Both move directions are charged
            // trials. A same-input bound never substitutes for the real trial.
            const auto gate = decideMTPReversibleProposalGate(policy, state, input, cost_profile);
            if (!gate.valid())
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            if (gate.consume_window)
            {
                if (!awaiting_confirmation) confirmation = {gate.next_depth, 0};
                if (!validMTPProposalConfirmation(confirmation, gate.next_depth,
                        static_cast<uint32_t>(minimum), static_cast<uint32_t>(maximum),
                        static_cast<uint32_t>(control[kDeviceGenerationControlDepthPromoteConsecutiveWindows]),
                        state.phase == MTPReversibleProposalPhase::ProbePending) ||
                    control[kDeviceGenerationControlDepthEvaluatedWindows] < 0 ||
                    control[kDeviceGenerationControlDepthEvaluatedWindows] == INT32_MAX)
                    return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            }
            if (!publish_device_generation_utility_state(state, gate.action, control))
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
            if (gate.consume_window)
            {
                if (!publish_device_generation_measured_confirmation(confirmation, control))
                    return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthPolicy);
                ++control[kDeviceGenerationControlDepthEvaluatedWindows];
                apply_device_generation_depth_change(static_cast<int>(gate.next_depth), current, control);
                consume_device_generation_depth_window(control);
            }
            return true;
        }
        const int required_samples =
            control[kDeviceGenerationControlDepthWindowSize] >
                    control[kDeviceGenerationControlDepthMinimumSamples]
                ? control[kDeviceGenerationControlDepthWindowSize]
                : control[kDeviceGenerationControlDepthMinimumSamples];
        int recommended = current;
        int promotion_streak =
            control[kDeviceGenerationControlDepthPromotionStreak];
        const bool cooldown_complete =
            control[kDeviceGenerationControlDepthStepsSinceChange] >=
            control[kDeviceGenerationControlDepthCooldownSteps];
        const int attempted =
            control[kDeviceGenerationControlDepthWindowAttemptedTokens];
        const int accepted =
            control[kDeviceGenerationControlDepthWindowAcceptedTokens];
        const int zero_accepts =
            control[kDeviceGenerationControlDepthWindowZeroAccepts];
        const int full_accepts =
            control[kDeviceGenerationControlDepthWindowFullAccepts];

        const int learned_target = current + learned_delta < minimum ? minimum
            : current + learned_delta > maximum ? maximum : current + learned_delta;
        // As on CPU, a learned move can use the minimum-sample window. Holds
        // retain evidence until the full window instead of resetting it early.
        const bool learned_move_ready = cooldown_complete && learned_matched &&
            learned_target != current &&
            verifier_runs >= control[kDeviceGenerationControlDepthMinimumSamples];
        if (verifier_runs < required_samples && !learned_move_ready)
            return true;

        if (cooldown_complete && learned_matched)
        {
            recommended = learned_target;
            promotion_streak = 0;
            ++control[kDeviceGenerationControlLearnedDepthMatchedWindows];
        }
        else if (cooldown_complete && current > minimum &&
            device_generation_rate_at_least(
                zero_accepts,
                verifier_runs,
                control[
                    kDeviceGenerationControlDepthDemoteZeroAcceptRatePPM]))
        {
            recommended = current - 1;
            promotion_streak = 0;
        }
        else if (cooldown_complete && current > minimum &&
                 !device_generation_rate_at_least(
                     accepted,
                     attempted,
                     control[
                         kDeviceGenerationControlDepthDemoteAcceptanceRatePPM]))
        {
            recommended = current - 1;
            promotion_streak = 0;
        }
        else if (cooldown_complete && current < maximum &&
                 zero_accepts == 0 &&
                 device_generation_rate_at_least(
                     full_accepts,
                     verifier_runs,
                     control[
                         kDeviceGenerationControlDepthPromoteFullAcceptRatePPM]))
        {
            ++promotion_streak;
            if (promotion_streak >=
                control[
                    kDeviceGenerationControlDepthPromoteConsecutiveWindows])
            {
                recommended = current + 1;
                promotion_streak = 0;
            }
        }
        else
        {
            promotion_streak = 0;
        }


        control[kDeviceGenerationControlDepthPromotionStreak] =
            promotion_streak;
        control[kDeviceGenerationControlDepthLastRecommendedDepth] =
            recommended;
        ++control[kDeviceGenerationControlDepthEvaluatedWindows];

        if (mode == static_cast<int>(DeviceGenerationPolicyMode::Dynamic))
            apply_device_generation_depth_change(recommended, current, control);
        consume_device_generation_depth_window(control);
        return true;
    }

    /**
     * @brief Append one compact verifier outcome to a device response ledger.
     *
     * The function enforces serial decode response semantics.  A rejected token
     * may be emitted at the end of transaction N and carried as verifier input
     * row zero in transaction N+1; the compact ABI marks that row with
     * `kSpecBatchMetaLeadingCommittedOutputCount`, and this controller refuses to
     * count it twice.  No malformed or over-budget output is silently clipped.
     *
     * @param compact_tokens Compact output-token row for one request.
     * @param output_token_stride Capacity of @p compact_tokens.
     * @param compact_meta Compact metadata row for the same request.
     * @param meta_stride Capacity of @p compact_meta.
     * @param response_tokens Persistent device response row.
     * @param response_capacity Capacity of @p response_tokens.
     * @param control Mutable controller row.
     * @param trace Optional exclusive bounded transaction trace bank.
     * @return true when the transaction was appended, or when the request was
     *         already complete and therefore required no mutation.
     */
    LLAMINAR_SAMPLING_HD bool append_speculative_outcome_to_device_generation(
        const int32_t *compact_tokens,
        int output_token_stride,
        const int *compact_meta,
        int meta_stride,
        int32_t *response_tokens,
        int response_capacity,
        int *control,
        MTPDepthTransactionTrace *trace = nullptr)
    {
        if (!control || !compact_tokens || !compact_meta || !response_tokens ||
            output_token_stride <= 0 ||
            meta_stride < kSpeculativeBatchMetaCount ||
            response_capacity <= 0)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidController);
        }
        if (control[kDeviceGenerationControlOk] == 0)
            return false;
        if (control[kDeviceGenerationControlRequestComplete] != 0)
            return true;
        if (control[kDeviceGenerationControlDepthPolicyMode] ==
            static_cast<int>(DeviceGenerationPolicyMode::Ordinary))
        {
            return fail_device_generation_control(
                control, DeviceGenerationError::InvalidDepthPolicy);
        }
        if (compact_meta[kSpecBatchMetaOk] == 0)
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidCompactOutcome);

        const int output_count = compact_meta[kSpecBatchMetaOutputCount];
        const int leading_count =
            compact_meta[kSpecBatchMetaLeadingCommittedOutputCount];
        const int expected_leading_count =
            control[kDeviceGenerationControlNextLeadingCommittedOutputCount];
        const int verifier_state_count =
            compact_meta[kSpecBatchMetaTargetVerifierStateCommitCount];
        const int accepted_prefix =
            compact_meta[kSpecBatchMetaAcceptedSpeculativePrefix];
        const int consumed_rows =
            compact_meta[kSpecBatchMetaConsumedVerifierRows];
        const int live_depth =
            control[kDeviceGenerationControlCurrentDraftDepth];
        const int live_verifier_rows =
            control[kDeviceGenerationControlActiveVerifierRowCount];

        if (output_count <= 0 || output_count > output_token_stride ||
            leading_count < 0 || leading_count > 1 ||
            leading_count > output_count)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidCompactOutcome);
        }
        if (leading_count != expected_leading_count)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::LeadingCommittedRowMismatch);
        }
        if (verifier_state_count < 0 || verifier_state_count > output_count ||
            verifier_state_count > live_verifier_rows ||
            accepted_prefix < 0 || accepted_prefix > live_depth ||
            consumed_rows < 0 || consumed_rows > live_verifier_rows)
        {
            // Validate before publishing any response bytes. Fixed policies and
            // budget-limited transactions intentionally skip depth learning;
            // that cannot make captured inactive capacity valid verifier work.
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidVerifierCounts);
        }

        const int newly_emitted_count = output_count - leading_count;
        if (newly_emitted_count <= 0)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::EmptyTransaction);
        }

        const int response_count =
            control[kDeviceGenerationControlResponseTokenCount];
        const int remaining_count =
            control[kDeviceGenerationControlRemainingTokenCount];
        if (response_count < 0 || remaining_count < newly_emitted_count)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::ResponseBudgetExceeded);
        }
        if (response_count + newly_emitted_count > response_capacity)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::ResponseCapacityExceeded);
        }

        const bool model_stopped = compact_meta[kSpecBatchMetaStoppedOnOutput] != 0;
        const int transaction_budget = control[kDeviceGenerationControlTransactionCommitBudget];
        const int published_state_count = verifier_state_count < transaction_budget
            ? verifier_state_count : transaction_budget;
        MTPPublicationWitness publication;
        if (!MTPPublicationWitness::fromCounts(output_count, leading_count, published_state_count,
                model_stopped, &publication))
            return fail_device_generation_control(control, DeviceGenerationError::InvalidCompactOutcome);

        if (trace)
        {
            const int previous_transactions = control[kDeviceGenerationControlTransactionCount];
            if (previous_transactions < 0 || previous_transactions >= kMTPDepthTransactionTraceCapacity ||
                (previous_transactions != 0 && (trace->magic != kMTPDepthTransactionTraceMagic ||
                 trace->version != kMTPDepthTransactionTraceVersion || trace->record_words != 3 ||
                 trace->capacity != kMTPDepthTransactionTraceCapacity)))
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthTransactionTrace);
            if (previous_transactions == 0)
            {
                trace->magic = kMTPDepthTransactionTraceMagic;
                trace->version = kMTPDepthTransactionTraceVersion;
                trace->record_words = 3;
                trace->capacity = kMTPDepthTransactionTraceCapacity;
                // Actual validated control before the first response/state
                // append. External QSA/lookup words are retained evidence,
                // never claimed reproducible by controller-input replay.
                for (int word = 0; word < kDeviceGenerationControlCount; ++word)
                    trace->initial_control[word] = control[word];
            }
        }

        for (int i = 0; i < newly_emitted_count; ++i)
        {
            response_tokens[response_count + i] =
                compact_tokens[leading_count + i];
        }

        const int next_response_count = response_count + newly_emitted_count;
        const int next_remaining_count = remaining_count - newly_emitted_count;
        /*
         * The compact outcome describes every physically evaluated verifier
         * row, while the transaction budget describes the serial-visible
         * prefix that may actually become live state.  Those counts differ at
         * a maintenance boundary.  In particular, a transaction entered with
         * a carried row zero may evaluate two physical rows while publishing
         * only row zero.  Its second output has already been emitted, but is
         * still the next transaction's condition token and must therefore be
         * skipped by that transaction's response append.
         *
         * Comparing output_count with verifier_state_count loses that carry:
         * verifier_state_count includes the row beyond the publication
         * boundary.  Derive the exact publication count from the same budget
         * consumed by derive_speculative_publication_metadata() so response,
         * KV, and recurrent-state ownership advance as one transaction.
         */
        const bool has_emitted_pending_condition =
            !model_stopped && output_count > published_state_count;
        const bool rejected_transaction =
            !model_stopped &&
            compact_meta[kSpecBatchMetaAllSpeculativeAccepted] == 0 &&
            compact_meta[kSpecBatchMetaCommitBoundaryClipped] == 0;
        const int active_depth =
            control[kDeviceGenerationControlCurrentDraftDepth];
        const bool budget_limited =
            transaction_budget < active_depth + 1;

        control[kDeviceGenerationControlResponseTokenCount] =
            next_response_count;
        control[kDeviceGenerationControlRemainingTokenCount] =
            next_remaining_count;
        control[kDeviceGenerationControlModelStopped] = model_stopped ? 1 : 0;
        control[kDeviceGenerationControlRequestComplete] =
            model_stopped || next_remaining_count == 0 ? 1 : 0;
        control[kDeviceGenerationControlTransactionCount] += 1;
        control[kDeviceGenerationControlNextLeadingCommittedOutputCount] =
            has_emitted_pending_condition ? 1 : 0;
        control[kDeviceGenerationControlTransactionCommitBudget] = 0;
        control[kDeviceGenerationControlAcceptedSpeculativeTokenCount] +=
            accepted_prefix;
        control[kDeviceGenerationControlRejectedTransactionCount] +=
            rejected_transaction ? 1 : 0;
        control[kDeviceGenerationControlConsumedVerifierRowCount] +=
            consumed_rows;
        control[kDeviceGenerationControlPublishedStateCommitCount] +=
            published_state_count;
        control[kDeviceGenerationControlAttemptedDraftTokenCount] +=
            active_depth;
        control[kDeviceGenerationControlVerifierTokenCount] +=
            active_depth + 1;
        control[kDeviceGenerationControlLastTransactionDraftDepth] =
            active_depth;
        control[kDeviceGenerationControlLastTransactionEmittedTokenCount] =
            newly_emitted_count;
        control[kDeviceGenerationControlErrorCode] =
            static_cast<int>(DeviceGenerationError::None);
        if (!record_device_generation_depth_observation(
                accepted_prefix, rejected_transaction, budget_limited, control, publication)) return false;
        if (trace)
        {
            MTPDepthTransactionTraceRecord encoded;
            if (!packMTPDepthTransactionTraceRecord(
                    {.pre_depth = active_depth, .accepted_prefix = accepted_prefix,
                     .post_depth = control[kDeviceGenerationControlCurrentDraftDepth],
                     .rollback = rejected_transaction, .budget_limited = budget_limited,
                     .incoming_debt = publication.incomingDebt(), .outgoing_debt = publication.outgoingDebt(),
                     .model_stopped = publication.modelStopped(),
                     .recommended_depth = control[kDeviceGenerationControlDepthLastRecommendedDepth],
                     .token_witness = next_response_count,
                     .evaluated_windows = control[kDeviceGenerationControlDepthEvaluatedWindows]}, &encoded))
                return fail_device_generation_control(control, DeviceGenerationError::InvalidDepthTransactionTrace);
            // Exactly one lane owns TransactionCount and its matching trace row.
            trace->records[control[kDeviceGenerationControlTransactionCount] - 1] = encoded;
        }
        return true;
    }

    /**
     * @brief Convert compact output rows into newly emitted serial decode rounds.
     *
     * The compact ABI permits exactly one leading row from an earlier transaction:
     * the pending rejection-correction condition.  Returning `-1` makes malformed
     * metadata fatal to device maintenance instead of silently double-counting it.
     */
    LLAMINAR_SAMPLING_HD int speculative_new_commit_count(
        int output_count,
        int leading_committed_output_count)
    {
        if (output_count <= 0 ||
            leading_committed_output_count < 0 ||
            leading_committed_output_count > 1 ||
            leading_committed_output_count > output_count)
        {
            return -1;
        }
        return output_count - leading_committed_output_count;
    }

    LLAMINAR_SAMPLING_HD uint64_t splitmix64(uint64_t x)
    {
#if defined(__CUDA_ARCH__)
        // CUDA 13.0 ptxas for sm_121 (GB10) lowers this 64-bit immediate add,
        // once folded with a preceding `seed + position * 8`, to a 32-bit
        // IADD3 of the low word only: the high constant and the carry vanish
        // and every seeded MTP draw differs from the host oracle (driver PTX
        // JIT and other architectures are unaffected). An explicit 32-bit
        // add-with-carry chain is bit-identical to the 64-bit addition and
        // cannot be fused into that lowering.
        unsigned int lo = static_cast<unsigned int>(x);
        unsigned int hi = static_cast<unsigned int>(x >> 32);
        asm("add.cc.u32 %0, %0, 0x7F4A7C15;\n\taddc.u32 %1, %1, 0x9E3779B9;"
            : "+r"(lo), "+r"(hi));
        x = (static_cast<uint64_t>(hi) << 32) | lo;
#else
        x += 0x9E3779B97F4A7C15ull;
#endif
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    LLAMINAR_SAMPLING_HD float uniform01(uint64_t seed, uint64_t offset)
    {
        const uint64_t bits = splitmix64(seed + offset);
        return static_cast<float>((bits >> 40) & 0xFFFFFFull) *
               (1.0f / 16777216.0f);
    }

    /**
     * @brief Deterministic MTP stochastic draw keyed by token position.
     *
     * vLLM-style speculative decoding may consume a draw in different graph
     * shapes: a bonus-ready row in one step can become the first token in the
     * next step, and verifier rows may be reduced entirely on device.  The draw
     * must therefore be keyed by logical output position and purpose instead
     * of by the host call order.  Keeping this helper shared lets CPU tests,
     * CUDA kernels, and ROCm kernels prove the same seeded thresholds.
     */
    LLAMINAR_SAMPLING_HD float mtp_spec_threshold_from_seed(
        uint64_t seed,
        int logical_position,
        int draw_purpose)
    {
        const uint64_t position =
            static_cast<uint64_t>(logical_position > 0 ? logical_position : 0);
        const uint64_t purpose =
            static_cast<uint64_t>(draw_purpose >= 0 ? draw_purpose : 0);
        return uniform01(
            seed,
            position * kMTPSpecDrawPurposesPerToken + purpose);
    }

    LLAMINAR_SAMPLING_HD float clamp_unit_threshold(float threshold)
    {
        return fminf(fmaxf(threshold, 0.0f), kMaxUnitThreshold);
    }

    /**
     * @brief Convert a uniform draw into vLLM-style inverse exponential noise.
     *
     * vLLM's stochastic rejection sampler picks recovered tokens by maximizing
     * `probability * inv_q[token]`, where `inv_q` is the reciprocal of an
     * exponential random variable. Keeping this tiny transform shared prevents
     * CPU, CUDA, and ROCm from drifting on clamp behavior near zero.
     */
    LLAMINAR_SAMPLING_HD float inverse_exponential_from_uniform(float uniform)
    {
        constexpr float kMinUniform = 1.0f / 16777216.0f;
        constexpr float kMinExponential = 1.0e-20f;
        const float u = fminf(fmaxf(uniform, kMinUniform), kMaxUnitThreshold);
        const float exponential = fmaxf(-logf(u), kMinExponential);
        return 1.0f / exponential;
    }

    LLAMINAR_SAMPLING_HD float speculative_accept_probability(
        float target_probability,
        float draft_probability)
    {
        if (!(target_probability > 0.0f) || !(draft_probability > 0.0f))
            return 0.0f;
        return fminf(1.0f, target_probability / draft_probability);
    }

    LLAMINAR_SAMPLING_HD float distribution_probability(
        const int *token_ids,
        const float *probs,
        int k,
        int token_id)
    {
        for (int i = 0; i < k; ++i)
        {
            if (token_ids[i] == token_id)
                return probs[i];
        }
        return 0.0f;
    }

    /**
     * @brief Sample a compact probability table and optionally return p(token).
     *
     * The selected probability is the stored compact-table probability for the
     * token that won the threshold scan. Keeping this helper shared prevents
     * CUDA, ROCm, and CPU-side verifier plumbing from drifting on edge cases
     * such as inactive token slots or clamped thresholds.
     */
    LLAMINAR_SAMPLING_HD int sample_distribution_with_threshold_and_probability(
        const int *token_ids,
        const float *probs,
        int k,
        float threshold,
        float *out_probability)
    {
        if (out_probability)
            *out_probability = 0.0f;

        float total = 0.0f;
        for (int i = 0; i < k; ++i)
        {
            if (token_ids[i] >= 0 && probs[i] > 0.0f)
                total += probs[i];
        }
        if (!(total > 0.0f))
            return -1;

        const float r = clamp_unit_threshold(threshold) * total;
        float cumulative = 0.0f;
        int selected = -1;
        for (int i = 0; i < k; ++i)
        {
            if (token_ids[i] < 0 || !(probs[i] > 0.0f))
                continue;
            if (selected < 0)
                selected = token_ids[i];
            cumulative += probs[i];
            if (r <= cumulative)
            {
                selected = token_ids[i];
                if (out_probability)
                    *out_probability = probs[i];
                break;
            }
        }
        if (out_probability && selected >= 0 && *out_probability == 0.0f)
            *out_probability = distribution_probability(token_ids, probs, k, selected);
        return selected;
    }

    LLAMINAR_SAMPLING_HD int build_topk_topp_distribution_from_sorted(
        const float *sorted_logits,
        const int *sorted_token_ids,
        int k,
        float top_p,
        float temperature,
        int *out_token_ids,
        float *out_probs,
        float *scratch_weights)
    {
        const float temp = temperature > 0.0f ? temperature : 1.0f;
        const float max_logit = sorted_logits[0];
        float total = 0.0f;
        for (int i = 0; i < k; ++i)
        {
            if (sorted_token_ids[i] < 0)
            {
                scratch_weights[i] = 0.0f;
                continue;
            }
            const float w = expf((sorted_logits[i] - max_logit) / temp);
            scratch_weights[i] = w;
            total += w;
        }

        int nucleus = k;
        if (total > 0.0f && top_p > 0.0f && top_p < 1.0f)
        {
            float cumulative = 0.0f;
            for (int i = 0; i < k; ++i)
            {
                cumulative += scratch_weights[i] / total;
                if (cumulative >= top_p)
                {
                    nucleus = i + 1;
                    break;
                }
            }
        }

        float nucleus_total = 0.0f;
        for (int i = 0; i < nucleus; ++i)
            nucleus_total += scratch_weights[i];

        int active = 0;
        for (int i = 0; i < k; ++i)
        {
            if (i < nucleus && nucleus_total > 0.0f && sorted_token_ids[i] >= 0)
            {
                out_token_ids[i] = sorted_token_ids[i];
                out_probs[i] = scratch_weights[i] / nucleus_total;
                ++active;
            }
            else
            {
                out_token_ids[i] = -1;
                out_probs[i] = 0.0f;
            }
        }
        return active;
    }

    LLAMINAR_SAMPLING_HD int sample_topk_topp_from_sorted_with_threshold(
        const float *sorted_logits,
        const int *sorted_token_ids,
        int k,
        float top_p,
        float temperature,
        float threshold,
        float *scratch_weights)
    {
        const float temp = temperature > 0.0f ? temperature : 1.0f;
        const float max_logit = sorted_logits[0];
        float total = 0.0f;
        for (int i = 0; i < k; ++i)
        {
            if (sorted_token_ids[i] < 0)
            {
                scratch_weights[i] = 0.0f;
                continue;
            }
            const float w = expf((sorted_logits[i] - max_logit) / temp);
            scratch_weights[i] = w;
            total += w;
        }

        if (!(total > 0.0f))
            return sorted_token_ids[0] >= 0 ? sorted_token_ids[0] : 0;

        int nucleus = k;
        if (top_p > 0.0f && top_p < 1.0f)
        {
            float cumulative = 0.0f;
            for (int i = 0; i < k; ++i)
            {
                cumulative += scratch_weights[i] / total;
                if (cumulative >= top_p)
                {
                    nucleus = i + 1;
                    break;
                }
            }
        }

        float nucleus_total = 0.0f;
        for (int i = 0; i < nucleus; ++i)
            nucleus_total += scratch_weights[i];
        if (!(nucleus_total > 0.0f))
            return sorted_token_ids[0] >= 0 ? sorted_token_ids[0] : 0;

        const float r = clamp_unit_threshold(threshold) * nucleus_total;
        float cumulative = 0.0f;
        int selected = sorted_token_ids[0] >= 0 ? sorted_token_ids[0] : 0;
        for (int i = 0; i < nucleus; ++i)
        {
            cumulative += scratch_weights[i];
            if (r <= cumulative)
            {
                selected = sorted_token_ids[i] >= 0 ? sorted_token_ids[i] : selected;
                break;
            }
        }
        return selected;
    }

    LLAMINAR_SAMPLING_HD int sample_distribution_with_threshold(
        const int *token_ids,
        const float *probs,
        int k,
        float threshold)
    {
        return sample_distribution_with_threshold_and_probability(
            token_ids,
            probs,
            k,
            threshold,
            nullptr);
    }

    LLAMINAR_SAMPLING_HD void speculative_verify_with_thresholds_and_draft_probability(
        const int *target_token_ids,
        const float *target_probs,
        const int *draft_token_ids,
        const float *draft_probs,
        int k,
        int draft_token,
        float sampled_draft_probability,
        bool has_sampled_draft_probability,
        float accept_threshold,
        float residual_threshold,
        int *out_token,
        int *out_accepted,
        float *out_accept_probability,
        float *out_accept_threshold)
    {
        const float p = distribution_probability(
            target_token_ids, target_probs, k, draft_token);
        const float q =
            has_sampled_draft_probability && sampled_draft_probability > 0.0f
                ? sampled_draft_probability
                : distribution_probability(draft_token_ids, draft_probs, k, draft_token);
        const float accept_probability = speculative_accept_probability(p, q);
        const float threshold = clamp_unit_threshold(accept_threshold);

        if (out_accept_probability)
            *out_accept_probability = accept_probability;
        if (out_accept_threshold)
            *out_accept_threshold = threshold;

        if (threshold < accept_probability)
        {
            *out_token = draft_token;
            *out_accepted = 1;
            return;
        }

        float residual_weights[kMaxTopK];
        float residual_total = 0.0f;
        for (int i = 0; i < k; ++i)
        {
            if (target_token_ids[i] < 0)
            {
                residual_weights[i] = 0.0f;
                continue;
            }
            const float q_i = distribution_probability(
                draft_token_ids,
                draft_probs,
                k,
                target_token_ids[i]);
            const float w = fmaxf(0.0f, target_probs[i] - q_i);
            residual_weights[i] = w;
            residual_total += w;
        }

        if (!(residual_total > 0.0f))
        {
            residual_total = 0.0f;
            for (int i = 0; i < k; ++i)
            {
                residual_weights[i] = target_token_ids[i] >= 0 ? target_probs[i] : 0.0f;
                residual_total += residual_weights[i];
            }
        }

        const float r = clamp_unit_threshold(residual_threshold) * residual_total;
        float cumulative = 0.0f;
        int selected = target_token_ids[0] >= 0 ? target_token_ids[0] : draft_token;
        for (int i = 0; i < k; ++i)
        {
            cumulative += residual_weights[i];
            if (r <= cumulative)
            {
                selected = target_token_ids[i] >= 0 ? target_token_ids[i] : selected;
                break;
            }
        }

        *out_token = selected;
        *out_accepted = 0;
    }

    LLAMINAR_SAMPLING_HD void speculative_verify_with_thresholds(
        const int *target_token_ids,
        const float *target_probs,
        const int *draft_token_ids,
        const float *draft_probs,
        int k,
        int draft_token,
        float accept_threshold,
        float residual_threshold,
        int *out_token,
        int *out_accepted,
        float *out_accept_probability,
        float *out_accept_threshold)
    {
        speculative_verify_with_thresholds_and_draft_probability(
            target_token_ids,
            target_probs,
            draft_token_ids,
            draft_probs,
            k,
            draft_token,
            0.0f,
            false,
            accept_threshold,
            residual_threshold,
            out_token,
            out_accepted,
            out_accept_probability,
            out_accept_threshold);
    }

    /**
     * @brief Verify a sampled greedy draft token against a compact target table.
     *
     * The vLLM-style greedy MTP proposal is a one-hot draft distribution:
     * `q(draft_token) = 1` and `q(other) = 0`.  The compact verifier can apply
     * the same rejection-sampling math without materializing a full draft
     * probability row.  On rejection, the residual distribution is therefore
     * the target distribution with the draft token removed.
     *
     * This helper deliberately uses the vLLM/no-draft acceptance convention
     * `threshold <= p/q`.  The older compact draft-table helper keeps its
     * historical strict comparison for backwards compatibility.
     */
    LLAMINAR_SAMPLING_HD void speculative_verify_with_thresholds_one_hot_draft(
        const int *target_token_ids,
        const float *target_probs,
        int k,
        int draft_token,
        float accept_threshold,
        float residual_threshold,
        int *out_token,
        int *out_accepted,
        float *out_accept_probability,
        float *out_accept_threshold)
    {
        const float p = distribution_probability(
            target_token_ids, target_probs, k, draft_token);
        const float accept_probability = speculative_accept_probability(p, 1.0f);
        const float threshold = clamp_unit_threshold(accept_threshold);

        if (out_accept_probability)
            *out_accept_probability = accept_probability;
        if (out_accept_threshold)
            *out_accept_threshold = threshold;

        if (threshold <= accept_probability)
        {
            *out_token = draft_token;
            *out_accepted = 1;
            return;
        }

        float residual_weights[kMaxTopK];
        float residual_total = 0.0f;
        for (int i = 0; i < k; ++i)
        {
            if (target_token_ids[i] < 0)
            {
                residual_weights[i] = 0.0f;
                continue;
            }

            const float q_i = target_token_ids[i] == draft_token ? 1.0f : 0.0f;
            const float w = fmaxf(0.0f, target_probs[i] - q_i);
            residual_weights[i] = w;
            residual_total += w;
        }

        if (!(residual_total > 0.0f))
        {
            residual_total = 0.0f;
            for (int i = 0; i < k; ++i)
            {
                residual_weights[i] = target_token_ids[i] >= 0 ? target_probs[i] : 0.0f;
                residual_total += residual_weights[i];
            }
        }

        const float r = clamp_unit_threshold(residual_threshold) * residual_total;
        float cumulative = 0.0f;
        int selected = target_token_ids[0] >= 0 ? target_token_ids[0] : draft_token;
        for (int i = 0; i < k; ++i)
        {
            cumulative += residual_weights[i];
            if (r <= cumulative)
            {
                selected = target_token_ids[i] >= 0 ? target_token_ids[i] : selected;
                break;
            }
        }

        *out_token = selected;
        *out_accepted = 0;
    }

    /**
     * @brief Verify one-hot greedy draft against a compact vLLM target table.
     *
     * This is the compact-table equivalent of the processed/full-probability
     * vLLM rejection kernels. Acceptance still uses `q(draft)=1`; rejection
     * samples the recovered token with inverse-exponential noise keyed by the
     * logical position and absolute vocabulary token id. Passing the full
     * vocabulary size preserves the same RNG offsets as the full-vocab path
     * even though this helper scans only the active compact support.
     */
    LLAMINAR_SAMPLING_HD void speculative_verify_with_thresholds_one_hot_draft_vllm_recovered(
        const int *target_token_ids,
        const float *target_probs,
        int k,
        int vocab_size,
        int draft_token,
        float accept_threshold,
        uint64_t inverse_sample_seed,
        int logical_position,
        int *out_token,
        int *out_accepted,
        float *out_accept_probability,
        float *out_accept_threshold)
    {
        const float p = distribution_probability(
            target_token_ids, target_probs, k, draft_token);
        const float accept_probability = speculative_accept_probability(p, 1.0f);
        const float threshold = clamp_unit_threshold(accept_threshold);

        if (out_accept_probability)
            *out_accept_probability = accept_probability;
        if (out_accept_threshold)
            *out_accept_threshold = threshold;

        if (threshold <= accept_probability)
        {
            *out_token = draft_token;
            *out_accepted = 1;
            return;
        }

        const uint64_t safe_position =
            static_cast<uint64_t>(logical_position > 0 ? logical_position : 0);
        const uint64_t safe_vocab =
            static_cast<uint64_t>(vocab_size > 0 ? vocab_size : k);
        float best_value = -1.0f;
        int best_token = -1;
        for (int i = 0; i < k; ++i)
        {
            const int token = target_token_ids[i];
            if (token < 0)
                continue;

            const float q_i = token == draft_token ? 1.0f : 0.0f;
            const float probability = fmaxf(0.0f, target_probs[i] - q_i);
            const uint64_t offset =
                safe_position * safe_vocab + static_cast<uint64_t>(token);
            const float uniform =
                uniform01(inverse_sample_seed ^ kInverseSampleDomain, offset);
            const float inverse_sample =
                inverse_exponential_from_uniform(uniform);
            const float value = probability * inverse_sample;
            if (value > best_value ||
                (value == best_value &&
                 (best_token < 0 || token < best_token)))
            {
                best_value = value;
                best_token = token;
            }
        }

        *out_token = best_token >= 0
                         ? best_token
                         : (target_token_ids[0] >= 0 ? target_token_ids[0] : draft_token);
        *out_accepted = 0;
    }

    /**
     * @brief Reduce row-wise speculative verifier decisions into one commit plan.
     *
     * Row kernels decide the stochastic accept/reject token independently. This
     * reducer applies the autoregressive semantics: emit tokens until the first
     * rejection or stop token, count the accepted speculative prefix, and expose
     * a ready token only when every verifier row accepted. The metadata layout
     * is fixed by SpeculativeBatchMetaIndex so host tests and GPU kernels cannot
     * drift.
     *
     * @param out_token_capacity Number of writable entries in `out_tokens`.
     *        The complete declared extent is initialized to `-1`, making the
     *        compact outcome byte-stable even when request rows share a larger
     *        configured batch stride.
     */
    LLAMINAR_SAMPLING_HD void summarize_speculative_verify_batch(
        int first_token,
        const int *row_tokens,
        const int *row_accepted,
        int row_count,
        const int *stop_tokens,
        int stop_token_count,
        int bonus_ready_token,
        int has_bonus_ready_token,
        int *out_tokens,
        int out_token_capacity,
        int *out_meta,
        const int *greedy_draft_tokens = nullptr)
    {
        initialize_invalid_speculative_batch_outcome(
            out_tokens,
            out_token_capacity,
            out_meta);
        if (!out_tokens || !out_meta ||
            row_count < 0 ||
            out_token_capacity < row_count + 1 ||
            stop_token_count < 0 ||
            stop_token_count > kSpeculativeBatchMaxStopTokens)
        {
            return;
        }

        if (first_token < 0)
        {
            out_meta[kSpecBatchMetaOk] = 0;
            return;
        }

        int output_count = 1;
        int consumed_rows = 0;
        int accepted_prefix = 0;
        int rejected_token = -1;
        bool stopped = false;
        for (int i = 0; i < stop_token_count; ++i)
        {
            if (stop_tokens && stop_tokens[i] == first_token)
            {
                stopped = true;
                break;
            }
        }
        bool all_accepted = true;
        out_tokens[0] = first_token;

        for (int row = 0; !stopped && row < row_count; ++row)
        {
            if (!row_tokens ||
                (!row_accepted && !greedy_draft_tokens) ||
                row_tokens[row] < 0)
            {
                out_meta[kSpecBatchMetaOk] = 0;
                return;
            }

            const int token = row_tokens[row];
            const bool accepted = row_accepted
                                      ? row_accepted[row] != 0
                                      : row_tokens[row] ==
                                            greedy_draft_tokens[row + 1];
            out_tokens[output_count++] = token;
            ++consumed_rows;

            if (accepted)
            {
                ++accepted_prefix;
            }
            else
            {
                all_accepted = false;
                rejected_token = token;
            }

            for (int i = 0; i < stop_token_count; ++i)
            {
                if (stop_tokens && stop_tokens[i] == token)
                {
                    stopped = true;
                    break;
                }
            }
            if (!accepted)
                break;
        }

        int ready_token = -1;
        int sampled_terminal = 0;
        if (!stopped && all_accepted)
        {
            if (!has_bonus_ready_token || bonus_ready_token < 0)
            {
                out_meta[kSpecBatchMetaOk] = 0;
                return;
            }
            ready_token = bonus_ready_token;
            sampled_terminal = 1;
        }

        const int commit_count =
            accepted_prefix + 1 < row_count + 1
                ? accepted_prefix + 1
                : row_count + 1;

        out_meta[kSpecBatchMetaOk] = 1;
        out_meta[kSpecBatchMetaOutputCount] = output_count;
        out_meta[kSpecBatchMetaAcceptedSpeculativePrefix] = accepted_prefix;
        out_meta[kSpecBatchMetaTargetVerifierStateCommitCount] = commit_count;
        out_meta[kSpecBatchMetaReadyToken] = ready_token;
        out_meta[kSpecBatchMetaRejectedVerifiedToken] = rejected_token;
        out_meta[kSpecBatchMetaStoppedOnOutput] = stopped ? 1 : 0;
        out_meta[kSpecBatchMetaAllSpeculativeAccepted] = all_accepted ? 1 : 0;
        out_meta[kSpecBatchMetaConsumedVerifierRows] = consumed_rows;
        out_meta[kSpecBatchMetaSampledTerminal] = sampled_terminal;
    }

    /**
     * @brief Reduce verifier rows without crossing a device-owned commit boundary.
     *
     * Dynamic MoE placement may change only between serial-visible decode
     * transactions. A grouped verifier can otherwise accept several rows and
     * carry execution past the exact token at which serial decode would run a
     * maintenance wave. This helper shortens the semantic transaction while
     * preserving the already-computed target samples and their logical
     * positions.
     *
     * If @p max_state_commit_rows is smaller than `row_count + 1`, at most
     * `max_state_commit_rows - 1` speculative rows are compared. The target
     * sample in the following verifier row becomes the ready condition token.
     * For example, a one-row commit budget emits only `first_token` and keeps
     * `row_tokens[0]` as the next condition. No row is resampled and no host
     * scalar participates in the decision.
     *
     * Rejection and stop-token semantics remain unchanged when either occurs
     * before the boundary. The ordinary terminal bonus is used only when the
     * complete declared verifier transaction fits inside the commit budget.
     *
     * @param max_state_commit_rows Positive number of verifier input states
     *        that may become visible before the next device maintenance edge.
     */
    LLAMINAR_SAMPLING_HD void
    summarize_speculative_verify_batch_at_commit_boundary(
        int first_token,
        const int *row_tokens,
        const int *row_accepted,
        int row_count,
        const int *stop_tokens,
        int stop_token_count,
        int bonus_ready_token,
        int has_bonus_ready_token,
        int max_state_commit_rows,
        int *out_tokens,
        int out_token_capacity,
        int *out_meta,
        const int *greedy_draft_tokens = nullptr,
        int leading_committed_output_count = 0)
    {
        if (max_state_commit_rows <= 0 ||
            leading_committed_output_count < 0 ||
            leading_committed_output_count > 1)
        {
            initialize_invalid_speculative_batch_outcome(
                out_tokens,
                out_token_capacity,
                out_meta);
            return;
        }

        const int full_commit_rows = row_count + 1;
        const int physical_commit_budget =
            max_state_commit_rows >=
                    full_commit_rows - leading_committed_output_count
                ? full_commit_rows
                : max_state_commit_rows + leading_committed_output_count;
        const int effective_commit_rows =
            physical_commit_budget < full_commit_rows
                ? physical_commit_budget
                : full_commit_rows;
        const int effective_row_count = effective_commit_rows - 1;
        const bool stopped_at_commit_boundary =
            effective_row_count < row_count;
        const int effective_bonus_ready_token =
            stopped_at_commit_boundary && row_tokens
                ? row_tokens[effective_row_count]
                : bonus_ready_token;
        const int has_effective_bonus_ready_token =
            stopped_at_commit_boundary
                ? (row_tokens && effective_bonus_ready_token >= 0 ? 1 : 0)
                : has_bonus_ready_token;

        summarize_speculative_verify_batch(
            first_token,
            row_tokens,
            row_accepted,
            effective_row_count,
            stop_tokens,
            stop_token_count,
            effective_bonus_ready_token,
            has_effective_bonus_ready_token,
            out_tokens,
            out_token_capacity,
            out_meta,
            greedy_draft_tokens);

        if (out_meta && out_meta[kSpecBatchMetaOk] != 0)
        {
            out_meta[kSpecBatchMetaLeadingCommittedOutputCount] =
                leading_committed_output_count;
        }

        /*
         * A maintenance boundary is a third successful outcome category.  It
         * is neither a rejection nor acceptance of the complete physical
         * verifier batch.  The ordinary reducer above intentionally evaluates
         * only the serial-visible prefix so it can reuse the exact stop and
         * rejection semantics.  If that entire prefix accepted, reinterpret
         * its synthetic "bonus" as the already-sampled condition token at the
         * maintenance edge and make the distinction explicit in the ABI.
         */
        if (stopped_at_commit_boundary &&
            out_meta &&
            out_meta[kSpecBatchMetaOk] != 0 &&
            out_meta[kSpecBatchMetaStoppedOnOutput] == 0 &&
            out_meta[kSpecBatchMetaAllSpeculativeAccepted] != 0 &&
            out_meta[kSpecBatchMetaSampledTerminal] != 0)
        {
            out_meta[kSpecBatchMetaAllSpeculativeAccepted] = 0;
            out_meta[kSpecBatchMetaSampledTerminal] = 0;
            out_meta[kSpecBatchMetaCommitBoundaryClipped] = 1;
        }
    }

    /**
     * @brief Reduce exactly the live verifier rows of a resident transaction.
     *
     * Captured comparison capacity is storage, not a semantic row count. A
     * carried condition grants an extra response slot at a commit boundary,
     * but never grants an extra draft beyond the device-selected depth. The
     * producer places the bonus sample at that live depth in @p row_tokens;
     * the separate capacity bonus is used only when the full capture is live.
     *
     * @param first_token Device-owned condition token for verifier row zero.
     * @param row_tokens Target decisions followed by the live bonus sample.
     * @param row_accepted Acceptance decisions, or null for greedy comparison.
     * @param greedy_draft_tokens Draft row including its leading condition.
     * @param comparison_capacity Number of retained comparison slots.
     * @param stop_tokens Request stop-token inventory.
     * @param stop_token_count Number of entries in the stop inventory.
     * @param capacity_bonus_token Bonus at the full captured depth.
     * @param has_bonus_token Whether the producer supplies a bonus sample.
     * @param control Sole device-owned generation controller.
     * @param out_tokens Compact output buffer.
     * @param out_token_capacity Writable compact token extent.
     * @param out_meta Canonical compact metadata row.
     */
    LLAMINAR_SAMPLING_HD void
    summarize_speculative_verify_batch_device_generation_controls(
        int first_token, const int *row_tokens, const int *row_accepted,
        const int *greedy_draft_tokens, int comparison_capacity,
        const int *stop_tokens, int stop_token_count,
        const int *capacity_bonus_token, int has_bonus_token,
        const int *control, int *out_tokens, int out_token_capacity,
        int *out_meta)
    {
        const int depth = control
            ? control[kDeviceGenerationControlCurrentDraftDepth] : 0;
        if (!control || control[kDeviceGenerationControlOk] == 0 ||
            depth <= 0 || depth > comparison_capacity ||
            control[kDeviceGenerationControlActiveVerifierRowCount] != depth + 1 ||
            !row_tokens || (has_bonus_token && !capacity_bonus_token))
        {
            initialize_invalid_speculative_batch_outcome(
                out_tokens, out_token_capacity, out_meta);
            return;
        }
        const int ready_token = has_bonus_token
            ? (depth < comparison_capacity ? row_tokens[depth] : *capacity_bonus_token)
            : -1;
        summarize_speculative_verify_batch_at_commit_boundary(
            first_token, row_tokens, row_accepted, depth,
            stop_tokens, stop_token_count, ready_token, has_bonus_token,
            control[kDeviceGenerationControlTransactionCommitBudget],
            out_tokens, out_token_capacity, out_meta, greedy_draft_tokens,
            control[kDeviceGenerationControlNextLeadingCommittedOutputCount]);
    }

    /**
     * @brief Derive live-state publication rows from compact verifier metadata.
     *
     * The compact stochastic verifier summary intentionally has two different
     * counts:
     *
     * - kSpecBatchMetaAcceptedSpeculativePrefix counts accepted MTP draft rows.
     * - kSpecBatchMetaTargetVerifierStateCommitCount counts verifier input
     *   rows whose target-model state is mathematically valid. This includes row
     *   zero, the first main-model token.
     *
     * Accepted-state publication starts from the second count, then clamps it to
     * @p max_state_commit_rows. The clamp represents the serial-visible response
     * boundary: a terminal all-accepted verifier row can be valid speculative
     * evidence while its input token must remain the pending condition token.
     * Keeping this tiny helper shared between CPU tests and GPU kernels prevents
     * CUDA, ROCm, and CPU from drifting on rejection and response-budget
     * boundaries.
     */
    LLAMINAR_SAMPLING_HD void derive_speculative_publication_metadata(
        const int *meta,
        int meta_stride,
        int request_index,
        int padded_state_rows_per_request,
        int base_cached_tokens,
        int max_state_commit_rows,
        int *out_restore_row,
        int *out_target_cached_tokens,
        int *out_accepted_state_count,
        int *out_ok,
        const int32_t *output_tokens = nullptr,
        int output_token_stride = 0,
        int32_t *out_next_condition_token = nullptr,
        int *out_all_drafts_accepted = nullptr,
        int *out_stopped = nullptr)
    {
        if (out_restore_row)
            *out_restore_row = -1;
        if (out_target_cached_tokens)
            *out_target_cached_tokens = base_cached_tokens;
        if (out_accepted_state_count)
            *out_accepted_state_count = 0;
        if (out_next_condition_token)
            *out_next_condition_token = -1;
        if (out_all_drafts_accepted)
            *out_all_drafts_accepted = 0;
        if (out_stopped)
            *out_stopped = 0;
        if (out_ok)
            *out_ok = 0;

        if (!meta ||
            meta_stride < kSpeculativeBatchMetaCount ||
            request_index < 0 ||
            padded_state_rows_per_request <= 0 ||
            base_cached_tokens < 0 ||
            max_state_commit_rows < 0 ||
            max_state_commit_rows > padded_state_rows_per_request)
        {
            return;
        }

        const int *request_meta =
            meta + static_cast<size_t>(request_index) *
                       static_cast<size_t>(meta_stride);
        if (request_meta[kSpecBatchMetaOk] == 0)
            return;

        const int verifier_state_count =
            request_meta[kSpecBatchMetaTargetVerifierStateCommitCount];
        if (verifier_state_count < 0 ||
            verifier_state_count > padded_state_rows_per_request)
        {
            return;
        }
        const int accepted_state_count =
            verifier_state_count < max_state_commit_rows
                ? verifier_state_count
                : max_state_commit_rows;

        if (out_accepted_state_count)
            *out_accepted_state_count = accepted_state_count;
        if (out_target_cached_tokens)
            *out_target_cached_tokens =
                base_cached_tokens + accepted_state_count;
        if (out_all_drafts_accepted)
            *out_all_drafts_accepted =
                request_meta[kSpecBatchMetaAllSpeculativeAccepted] != 0 ? 1 : 0;
        if (out_stopped)
            *out_stopped =
                request_meta[kSpecBatchMetaStoppedOnOutput] != 0 ? 1 : 0;
        if (out_next_condition_token && output_tokens && output_token_stride > 0)
        {
            const int ready_token =
                request_meta[kSpecBatchMetaReadyToken];
            const bool sampled_terminal =
                request_meta[kSpecBatchMetaSampledTerminal] != 0;
            const bool commit_boundary_clipped =
                request_meta[kSpecBatchMetaCommitBoundaryClipped] != 0;
            const int output_count =
                request_meta[kSpecBatchMetaOutputCount];
            const bool publication_clipped =
                accepted_state_count < verifier_state_count;
            if (publication_clipped &&
                accepted_state_count >= 0 &&
                accepted_state_count < output_count &&
                accepted_state_count < output_token_stride)
            {
                /*
                 * The first verifier output beyond the published state prefix is
                 * the exact serial condition token.  A sampled terminal token is
                 * one generation farther ahead and must not cross this boundary.
                 */
                *out_next_condition_token =
                    output_tokens[static_cast<size_t>(request_index) *
                                      static_cast<size_t>(output_token_stride) +
                                  static_cast<size_t>(accepted_state_count)];
            }
            else if ((sampled_terminal || commit_boundary_clipped) &&
                     ready_token >= 0)
            {
                *out_next_condition_token = ready_token;
            }

            if (*out_next_condition_token < 0 &&
                output_count > 0 && output_count <= output_token_stride)
            {
                *out_next_condition_token =
                    output_tokens[static_cast<size_t>(request_index) *
                                      static_cast<size_t>(output_token_stride) +
                                  static_cast<size_t>(output_count - 1)];
            }
        }
        if (out_restore_row && accepted_state_count > 0)
        {
            *out_restore_row =
                request_index * padded_state_rows_per_request +
                accepted_state_count - 1;
        }
        if (out_ok)
            *out_ok = 1;
    }

    /**
     * @brief Commit one compact outcome and derive its live-state publication.
     *
     * GPU generation used to launch one scalar kernel to append response tokens
     * and a second scalar kernel to derive the accepted KV/recurrent-state row.
     * Both operations consume the same compact token/metadata row, run on the
     * same producer stream, and form one indivisible serial-decode transaction.
     * Keeping them in separate launches added latency and allowed later callers
     * to accidentally publish state without first committing the response
     * ledger.  This shared helper makes that illegal by construction.
     *
     * Publication is validated before response bytes are mutated.  Response
     * append is then all-or-nothing: its helper validates every count and
     * capacity before copying tokens.  If either half fails, @p out_ok is zero
     * and the resident controller becomes terminal, so downstream publication
     * kernels cannot expose a partially committed transaction.
     *
     * @param output_tokens Compact output rows for every request.
     * @param output_token_stride Compact token capacity per request.
     * @param meta Compact metadata rows for every request.
     * @param meta_stride Compact metadata capacity per request.
     * @param request_index Request row owned by this invocation.
     * @param padded_state_rows_per_request Static verifier graph row capacity.
     * @param base_cached_tokens Device-owned cache count before verifier replay.
     * @param response_tokens Persistent response row for this request.
     * @param response_capacity Persistent response-row capacity.
     * @param control Persistent generation-controller row.  Its current
     *        transaction budget is the sole publication limit.
     * @param trace Optional exclusive bounded transaction trace bank; its append shares this commit.
     * @return true only when response and publication state were both committed.
     */
    LLAMINAR_SAMPLING_HD bool
    commit_device_generation_and_derive_speculative_publication_metadata(
        const int32_t *output_tokens,
        int output_token_stride,
        int *meta,
        int meta_stride,
        int request_index,
        int padded_state_rows_per_request,
        int base_cached_tokens,
        int32_t *response_tokens,
        int response_capacity,
        int *control,
        int *out_restore_row,
        int *out_target_cached_tokens,
        int *out_accepted_state_count,
        int *out_ok,
        int32_t *out_next_condition_token = nullptr,
        int *out_all_drafts_accepted = nullptr,
        int *out_stopped = nullptr,
        MTPDepthTransactionTrace *trace = nullptr)
    {
        /*
         * Validate every required address and geometry before either helper can
         * derive a request-row address.  Backend launchers enforce the same
         * contract on the host, but this device-side guard is still essential:
         * graph node parameters are mutable, and a malformed replay must become
         * a terminal request error instead of performing undefined pointer
         * arithmetic or publishing stale metadata.
         */
        if (!output_tokens ||
            output_token_stride <= 0 ||
            !meta ||
            meta_stride < kSpeculativeBatchMetaCount ||
            request_index < 0 ||
            padded_state_rows_per_request <= 0 ||
            base_cached_tokens < 0 ||
            !response_tokens ||
            response_capacity <= 0 ||
            !control ||
            !out_restore_row ||
            !out_target_cached_tokens ||
            !out_accepted_state_count ||
            !out_ok)
        {
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidPublicationMetadata);
        }

        /*
         * A successfully completed request is an absorbing state.  A static
         * graph may reach this node again before its device-side loop observes
         * the terminal predicate, but stale verifier scratch must never turn a
         * successful terminal controller into an error or republish an old
         * accepted row.  Publish an explicitly inert state transaction while
         * preserving the last valid condition-token value: speculative readers
         * can safely drain already-enqueued work, while every live-state
         * publisher sees `out_ok == 0` and a negative restore row.
         *
         * This check deliberately precedes every compact-metadata read.  Once
         * terminal, those bytes are outside the request state machine and are
         * neither trusted nor repaired.
         */
        if (control[kDeviceGenerationControlOk] != 0 &&
            control[kDeviceGenerationControlRequestComplete] != 0)
        {
            *out_restore_row = -1;
            *out_target_cached_tokens = base_cached_tokens;
            *out_accepted_state_count = 0;
            *out_ok = 0;
            if (out_all_drafts_accepted)
                *out_all_drafts_accepted = 0;
            if (out_stopped)
                *out_stopped = 1;
            return true;
        }

        *out_ok = 0;
        if (control[kDeviceGenerationControlOk] == 0)
            return false;

        int *request_meta =
            meta + static_cast<size_t>(request_index) *
                       static_cast<size_t>(meta_stride);
        const int transaction_commit_budget =
            control[kDeviceGenerationControlTransactionCommitBudget];

        derive_speculative_publication_metadata(
            meta,
            meta_stride,
            request_index,
            padded_state_rows_per_request,
            base_cached_tokens,
            transaction_commit_budget,
            out_restore_row,
            out_target_cached_tokens,
            out_accepted_state_count,
            out_ok,
            output_tokens,
            output_token_stride,
            out_next_condition_token,
            out_all_drafts_accepted,
            out_stopped);

        if (!out_ok || *out_ok == 0)
        {
            request_meta[kSpecBatchMetaOk] = 0;
            return fail_device_generation_control(
                control,
                DeviceGenerationError::InvalidPublicationMetadata);
        }

        const int32_t *request_output_tokens =
            output_tokens + static_cast<size_t>(request_index) *
                                static_cast<size_t>(output_token_stride);
        if (!append_speculative_outcome_to_device_generation(
                request_output_tokens,
                output_token_stride,
                request_meta,
                meta_stride,
                response_tokens,
                response_capacity,
                control, trace))
        {
            *out_ok = 0;
            request_meta[kSpecBatchMetaOk] = 0;
            return false;
        }
        return true;
    }

    /**
     * @brief Derive shifted MTP-KV counts from canonical primary publication.
     *
     * The primary publication transaction has already validated compact
     * verifier metadata and applied the resident response/maintenance budget.
     * Re-reading compact metadata here would repeat that policy with another
     * scalar input and could let main and shifted caches publish different
     * prefixes.  This helper therefore accepts only the canonical primary
     * output: base count, committed target count, and publication validity.
     *
     * The frozen model origin defines the exact prefix offset. Ordinary depth
     * `d` trails main by `d+1`; QFN depth0 retains the visible token-zero seed
     * and therefore has offset0. The accepted count is the delta between the
     * correspondingly projected primary endpoints. No second commit limit or
     * device-count mirror participates.
     */
    LLAMINAR_SAMPLING_HD void
    derive_shifted_speculative_publication_metadata_from_primary(
        int base_cached_tokens,
        int main_target_cached_tokens,
        int main_publication_ok,
        int mtp_depth,
        int *out_target_cached_tokens,
        int *out_accepted_state_count,
        int *out_ok, MTPShiftedCacheOrigin origin=MTPShiftedCacheOrigin::SuccessorPairsOnly)
    {
        if (out_target_cached_tokens)
            *out_target_cached_tokens = 0;
        if (out_accepted_state_count)
            *out_accepted_state_count = 0;
        if (out_ok)
            *out_ok = 0;

        if (mtpShiftedPrefixOffset(origin,mtp_depth)<0 ||
            base_cached_tokens < 0 ||
            main_target_cached_tokens < base_cached_tokens ||
            main_publication_ok == 0)
            return;

        const int shift = mtpShiftedPrefixOffset(origin,mtp_depth);
        const int base_shifted =
            base_cached_tokens > shift ? base_cached_tokens - shift : 0;
        const int target_shifted =
            main_target_cached_tokens > shift
                ? main_target_cached_tokens - shift
                : 0;
        const int accepted_shifted =
            target_shifted >= base_shifted
                ? target_shifted - base_shifted
                : 0;

        if (out_target_cached_tokens)
            *out_target_cached_tokens = target_shifted;
        if (out_accepted_state_count)
            *out_accepted_state_count = accepted_shifted;
        if (out_ok)
            *out_ok = 1;
    }

    /**
     * @brief Prepare valid shifted-MTP suffix tokens without reading metadata on host.
     *
     * LocalTP device-resident publication may need to append shifted sidecar KV
     * rows for accepted verifier outputs after the first sidecar-owned row.  The
     * accepted-state count is stored in compact device metadata, so GPU callers
     * use this helper to build a fixed-shape sidecar token rowset while preserving
     * the exact serial boundary:
     *
     * - rows before `accepted_state_count - first_output_token_index` copy the
     *   matching compact output token,
     * - rows beyond that boundary receive @p filler_token and are discarded by the
     *   later shifted-KV publication count,
     * - invalid metadata never copies speculative output tokens.
     */
    LLAMINAR_SAMPLING_HD void prepare_speculative_shifted_kv_tokens(
        const int *meta,
        int meta_stride,
        const int32_t *output_tokens,
        int output_token_stride,
        int request_index,
        int first_output_token_index,
        int row_count,
        int32_t filler_token,
        int32_t *out_tokens)
    {
        if (!out_tokens || row_count <= 0)
            return;

        for (int row = 0; row < row_count; ++row)
            out_tokens[row] = filler_token;

        if (!meta ||
            !output_tokens ||
            meta_stride < kSpeculativeBatchMetaCount ||
            output_token_stride <= first_output_token_index ||
            request_index < 0 ||
            first_output_token_index < 0)
        {
            return;
        }

        const int *request_meta =
            meta + static_cast<size_t>(request_index) *
                       static_cast<size_t>(meta_stride);
        if (request_meta[kSpecBatchMetaOk] == 0)
            return;

        const int accepted_state_count =
            request_meta[kSpecBatchMetaTargetVerifierStateCommitCount];
        const int output_count = request_meta[kSpecBatchMetaOutputCount];
        const int32_t *request_tokens =
            output_tokens + static_cast<size_t>(request_index) *
                                static_cast<size_t>(output_token_stride);
        if (output_count < 0 || output_count > output_token_stride)
            return;
        if (output_count > 0)
        {
            const int32_t live_filler = request_tokens[0];
            for (int row = 0; row < row_count; ++row)
                out_tokens[row] = live_filler;
        }
        if (accepted_state_count <= first_output_token_index ||
            output_count <= first_output_token_index)
        {
            return;
        }

        const int accepted_suffix_rows =
            accepted_state_count - first_output_token_index;
        const int output_suffix_rows =
            output_count - first_output_token_index;
        const int copy_rows =
            accepted_suffix_rows < output_suffix_rows
                ? accepted_suffix_rows
                : output_suffix_rows;
        const int bounded_copy_rows =
            copy_rows < row_count ? copy_rows : row_count;
        for (int row = 0; row < bounded_copy_rows; ++row)
        {
            out_tokens[row] =
                request_tokens[first_output_token_index + row];
        }
    }

    /**
     * @brief Decide whether a speculative batch needs a bonus ready token.
     *
     * GPU lazy verifier kernels use this before sampling the bonus distribution:
     * if the first token stops, any verifier row stops, or any verifier row
     * rejects, the bonus token is not semantically consumed and should not burn
     * a stochastic sample.  The full reducer still owns the final metadata; this
     * helper only answers the cheap "is bonus needed?" question from the same
     * shared semantics.
     */
    LLAMINAR_SAMPLING_HD bool speculative_batch_needs_bonus_ready_token(
        int first_token,
        const int *row_tokens,
        const int *row_accepted,
        int row_count,
        const int *stop_tokens,
        int stop_token_count)
    {
        if (first_token < 0 ||
            row_count < 0 ||
            stop_token_count < 0 ||
            stop_token_count > kSpeculativeBatchMaxStopTokens)
        {
            return false;
        }

        for (int i = 0; i < stop_token_count; ++i)
        {
            if (stop_tokens && stop_tokens[i] == first_token)
                return false;
        }

        for (int row = 0; row < row_count; ++row)
        {
            if (!row_tokens || !row_accepted || row_tokens[row] < 0)
                return false;

            const int token = row_tokens[row];
            if (row_accepted[row] == 0)
                return false;

            for (int i = 0; i < stop_token_count; ++i)
            {
                if (stop_tokens && stop_tokens[i] == token)
                    return false;
            }
        }

        return true;
    }

    /**
     * @brief Summarize greedy speculative verifier rows from device tokens.
     *
     * `verifier_tokens[row]` is the target-model greedy token for verifier row
     * `row`. `draft_tokens[0]` is the first already-sampled target token and
     * `draft_tokens[row + 1]` is the speculative draft token checked by
     * `verifier_tokens[row]`. `verifier_tokens[compare_row_count]` is the bonus
     * ready token consumed only when every speculative row accepts.
     */
    LLAMINAR_SAMPLING_HD void summarize_greedy_speculative_verify_batch(
        int first_token,
        const int *verifier_tokens,
        const int *draft_tokens,
        int compare_row_count,
        const int *stop_tokens,
        int stop_token_count,
        int *out_tokens,
        int out_token_capacity,
        int *out_meta)
    {
        if (!verifier_tokens || !draft_tokens || compare_row_count < 0)
        {
            if (out_meta)
                out_meta[kSpecBatchMetaOk] = 0;
            return;
        }

        const int bonus_ready_token = verifier_tokens[compare_row_count];
        summarize_speculative_verify_batch(
            first_token,
            verifier_tokens,
            /*row_accepted=*/nullptr,
            compare_row_count,
            stop_tokens,
            stop_token_count,
            bonus_ready_token,
            /*has_bonus_ready_token=*/1,
            out_tokens,
            out_token_capacity,
            out_meta,
            draft_tokens);
    }

    /**
     * @brief Greedy companion to the device-owned commit-boundary reducer.
     *
     * `verifier_tokens[compare_row_count]` remains the ordinary bonus sample.
     * When the maintenance boundary is earlier, the shared boundary reducer
     * instead promotes `verifier_tokens[max_state_commit_rows - 1]` to the
     * ready condition token without changing its value or logical position.
     */
    LLAMINAR_SAMPLING_HD void
    summarize_greedy_speculative_verify_batch_at_commit_boundary(
        int first_token,
        const int *verifier_tokens,
        const int *draft_tokens,
        int compare_row_count,
        const int *stop_tokens,
        int stop_token_count,
        int max_state_commit_rows,
        int *out_tokens,
        int out_token_capacity,
        int *out_meta,
        int leading_committed_output_count = 0)
    {
        if (!verifier_tokens || !draft_tokens || compare_row_count < 0)
        {
            if (out_meta)
                out_meta[kSpecBatchMetaOk] = 0;
            return;
        }

        summarize_speculative_verify_batch_at_commit_boundary(
            first_token,
            verifier_tokens,
            /*row_accepted=*/nullptr,
            compare_row_count,
            stop_tokens,
            stop_token_count,
            verifier_tokens[compare_row_count],
            /*has_bonus_ready_token=*/1,
            max_state_commit_rows,
            out_tokens,
            out_token_capacity,
            out_meta,
            draft_tokens,
            leading_committed_output_count);
    }

} // namespace llaminar2::sampling_math

#undef LLAMINAR_SAMPLING_HD
#undef LLAMINAR_DEPTH_CONTROL_HD
