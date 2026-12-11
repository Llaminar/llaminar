/**
 * @file DeviceSampler.h
 * @brief GPU-side sampling across tensor-parallel device runners
 *
 * Extracted from RankOrchestrator to isolate GPU sampling logic:
 * per-device argmax (greedy) and top-k/top-p (non-greedy) with cross-device
 * result merging on host.
 *
 * @author David Sanftenberg
 * @date April 2026
 */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace llaminar2
{

    class IInferenceRunner;
    struct DistributedRejectionResult;
    struct DistributedSampleResult;
    struct LogitsLocalInfo;
    struct PartitionEnclosure;
    struct SamplingParams;

    /**
     * @brief GPU-side sampling across tensor-parallel device runners.
     *
     * For greedy sampling: runs argmax on each device's local logits shard via
     * IBackend::argmaxF32(), then picks the global winner on host. Only 8 bytes
     * (float value + int index) are transferred per device instead of the full
     * vocab shard (~600 KB per device for 152K vocab).
     *
     * For non-greedy sampling: runs top-k on each device via IBackend::topKF32(),
     * merges candidates on host, applies temperature + softmax + top-p nucleus
     * filtering, then multinomial samples.
     *
     * All methods return -1 if device-side shard sampling is unsupported
     * (single device, CPU-only, no column-parallel LM head, backend
     * unavailable). Callers may choose host sampling only for explicit CPU-only
     * execution; GPU decode treats -1 as a hard failure.
     */
    class DeviceSampler
    {
    public:
        /**
         * @brief GPU-side greedy argmax across TP device runners.
         *
         * @param runners Device runners with logits_local on GPU
         * @return Token ID (>= 0) if succeeded, -1 if not supported
         */
        static int sampleGreedy(const std::vector<std::unique_ptr<IInferenceRunner>> &runners);

        /**
         * @brief Greedy argmax across already-collected local logits views.
         *
         * This is used for main logits, MTP sidecar logits, and all-position
         * verifier logits. GPU views use backend argmax when scratch is
         * available; CPU views sample directly from the local tensor data.
         */
        static int sampleGreedyFromLocalInfos(const std::vector<LogitsLocalInfo> &infos,
                                              int row = 0);

        /**
         * @brief Greedy argmax for several contiguous rows across TP shards.
         *
         * This preserves sampleGreedyFromLocalInfos() semantics exactly: each
         * row is reduced locally per shard, then the host selects the global
         * winner with the same lower-token-id tie break used by serial row
         * sampling. GPU inputs must be row-contiguous because the backend
         * batched argmax API has no explicit row-stride parameter.
         */
        static bool sampleGreedyRowsFromLocalInfos(
            const std::vector<LogitsLocalInfo> &infos,
            int start_row,
            int row_count,
            int32_t *out_tokens);

        /**
         * @brief Callback selecting up to shard_k top logits from one shard row.
         *
         * Implementations must write at most shard_k entries (where
         * 1 <= shard_k <= min(params.top_k, info.vocab_local)) into
         * out_values[0..shard_k-1] and out_indices[0..shard_k-1], using local
         * column indices in [0, info.vocab_local).
         */
        using ShardTopKSelector = std::function<bool(
            const LogitsLocalInfo &info,
            int row,
            int shard_k,
            float *out_values,
            int *out_indices)>;

        /**
         * @brief GPU-side sampling with bounded top-k/top-p support.
         *
         * For greedy params, delegates to sampleGreedy(). For non-greedy,
         * requires 1 <= params.top_k <= sampling_math::kMaxTopK (256); disabled
         * top-k (<= 0) and values above kMaxTopK return -1 instead of silently
         * clamping and truncating full-vocabulary top-p support.
         *
         * @param runners Device runners with logits_local on GPU
         * @param params Sampling parameters (temperature, top_k, top_p, seed)
         * @param threshold Caller-provided uniform draw in [0, 1), already keyed
         *                  by the request's logical output position.
         * @return Token ID (>= 0) if succeeded, -1 if not supported
         */
        static int sample(const std::vector<std::unique_ptr<IInferenceRunner>> &runners,
                          const SamplingParams &params,
                          float threshold);

        /**
         * @brief Bounded top-k/top-p sampling across already-collected local logits views.
         *
         * Applies the same explicit vocab_offset mapping, lower-global-ID tie
         * breaking, per-shard min(top_k, vocab_local) selection, and local-index
         * bounds checks across GPU and CPU shard views. Rejects top_k <= 0 or
         * top_k > sampling_math::kMaxTopK with -1 instead of silently clamping.
         */
        static int sampleFromLocalInfos(const std::vector<LogitsLocalInfo> &infos,
                                        const SamplingParams &params,
                                        float threshold,
                                        int row = 0);

        /**
         * @brief Bounded top-k/top-p merge over local logits views using an explicit shard selector.
         *
         * Shares the exact production offset resolution, short-shard k clamping,
         * local-index bounds validation, deterministic tie sorting, and nucleus
         * sampling while allowing device-free contract tests to replay backend
         * top-k behaviors.
         */
        static int sampleFromLocalInfosWithTopKSelector(
            const std::vector<LogitsLocalInfo> &infos,
            const SamplingParams &params,
            float threshold,
            int row,
            const ShardTopKSelector &shard_topk_selector);

        /**
         * @brief Zero-AllGather exact full-support (`top_k <= 0` or arbitrary `top_k > 0`)
         *        distributed sampling across CPU-accessible local logits shards (Track 14A).
         *
         * Supports arbitrary `top_k` (including `top_k <= 0` full-vocabulary support and
         * `top_k > 256`), exact shifted-log `min_p`, and exact `top_p` nucleus sampling
         * with commutative `2^-44` fixed-point lattice mass and exact global-ID tie
         * resolution. Never performs silent GPU D2H transfers; returns -1 for GPU-resident
         * views (which use the captured GPU PeerPush kernels in `DistributedStochasticSamplerGPU.h`).
         */
        static int sampleFullSupportFromLocalInfos(
            const std::vector<LogitsLocalInfo> &infos,
            const SamplingParams &params,
            float threshold,
            int row = 0,
            float min_p = 0.0f,
            DistributedSampleResult *out_result = nullptr);

        /**
         * @brief Zero-AllGather exact distributed stochastic MTP rejection & residual
         *        resampling across sharded target (and optional aligned draft) logits
         *        (Track 14A + optional Track 11/14B partition-enclosure early accept).
         *
         * Returns `ok == false` with `token_id == -1` on invalid or GPU-only views.
         */
        static DistributedRejectionResult verifyStochasticMTPRowFromLocalInfos(
            const std::vector<LogitsLocalInfo> &target_infos,
            const std::vector<LogitsLocalInfo> &draft_infos,
            int draft_token_id,
            const SamplingParams &params,
            float u_accept,
            float u_residual,
            int row = 0,
            float min_p = 0.0f,
            const PartitionEnclosure *enclosure = nullptr,
            double optional_draft_unnorm_p = 0.0,
            double optional_draft_q = 0.0);
    };

} // namespace llaminar2
