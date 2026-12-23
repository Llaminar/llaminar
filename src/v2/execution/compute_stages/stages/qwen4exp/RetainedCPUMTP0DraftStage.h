/**
 * @file RetainedCPUMTP0DraftStage.h
 * @brief Participant-local CPU persistent single-OMP megakernel lowering for Qwen4Exp MTP0.
 *
 * Contracts the entire CPU MTP0 predictor graph (`seq_len == 1`) into a single
 * `CPURetainedTeamMode::CollectiveTeam` megakernel stage:
 *   1. `lowerRetainedCPUMTP0Draft`: fuses `mtp0_norm_hidden`, `mtp0_norm_embedding`,
 *      `mtp0_concat`, 4-row weight-reused TP-sharded `mtp0_fc`, `MTP0_hc_attn_*`,
 *      `MTP0_qkv_proj` (TP-sharded when replicated), `MTP0_q_gate_split`, `MTP0_q_norm`,
 *      `MTP0_k_norm`, `MTP0_rope`, `MTP0_kv_append`, GQA-grouped split-KV `MTP0_attention`,
 *      `MTP0_attn_output_gate`, TP-sharded `MTP0_wo_proj` + optional `MTP0_wo_allreduce`,
 *      `MTP0_hc_attn_write`, `MTP0_hc_ffn_*`, TP-sharded `MTP0_moe_routing`, fused
 *      `MTP0_shared_expert_ffn` + `MTP0_moe_expert_ffn` + `MTP0_shared_expert_gate` +
 *      optional `MTP0_ffn_allreduce`, and `MTP0_hc_ffn_write` + `mtp0_hc_head_*` ->
 *      `mtp0_final_norm` into ONE persistent stage that shares the exact same retained
 *      OpenMP team with `mtp0_embedding` (`MasterSingle`) and `mtp0_lm_head` (`CollectiveTeam`).
 *   2. `lowerRetainedCPUMTP0ShiftedKV`: fuses the `kv_cache_only` (`1 <= seq_len <= 16`)
 *      shifted-KV catchup path (`mtp0_norm_hidden` through `MTP0_kv_append`) into ONE
 *      persistent `CollectiveTeam` stage sharing the retained OpenMP team with
 *      `mtp0_embedding`.
 *
 * General across all 18 NativeQuantised codebooks, FP16/BF16/FP32 weights, AQ8/Q8_1/FP16/FP32/
 * Q16_1/TQ4/TQ8 KV caches, Scalar/AVX2/AVX-512/NEON ISAs, and arbitrary CPU TP counts.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;
    class ITPContext;

    /**
     * @brief Contract a participant-local CPU MTP0 draft graph (`seq_len == 1, !kv_cache_only`)
     *        from input-mix norms through terminal `hc_head` (`mtp0_final_norm`) into one
     *        persistent `CollectiveTeam` megakernel.
     *
     * @param graph Participant-local MTP0 ComputeGraph (built before `mtp0_lm_head` or with it).
     * @param mtpPrefix Predictor outer prefix (e.g. `"mtp0_"`).
     * @param layerPrefix Predictor inner layer prefix (e.g. `"MTP0_"`).
     * @param embeddingReady Terminal node of the embedding prefix (`"mtp0_embedding"` or
     *                       `"mtp0_embedding_allreduce"`).
     * @param headReady Terminal node of the predictor HC head collapse (`"mtp0_final_norm"`).
     * @param tpCtx Optional TP context for in-team `ShmemSpin` sharding/collectives.
     * @return True if the MTP0 draft body was lowered into `RetainedCPUMTP0DraftStage`.
     */
    bool lowerRetainedCPUMTP0Draft(ComputeGraph &graph,
                                   const std::string &mtpPrefix,
                                   const std::string &layerPrefix,
                                   const std::string &embeddingReady,
                                   const std::string &headReady,
                                   ITPContext *tpCtx = nullptr);

    /**
     * @brief Contract a participant-local CPU MTP0 shifted-KV catchup graph
     *        (`1 <= seq_len <= 16, kv_cache_only == true`) from input-mix norms through
     *        `MTP0_kv_append` into one persistent `CollectiveTeam` megakernel.
     *
     * @param graph Participant-local MTP0 shifted-KV ComputeGraph.
     * @param mtpPrefix Predictor outer prefix (e.g. `"mtp0_"`).
     * @param layerPrefix Predictor inner layer prefix (e.g. `"MTP0_"`).
     * @param embeddingReady Terminal node of the embedding prefix.
     * @param kvAppendTerminal Terminal KV-append node (e.g. `"MTP0_kv_append"`).
     * @param tpCtx Optional TP context for in-team `ShmemSpin` sharding.
     * @param replicatedKvWeights True when `wk`/`wv` hold identical full KV matrices on every
     *                            TP rank (`FullModelPerParticipant`); false when KV heads are
     *                            already sharded per rank (`PrimaryTensorParallelShard`).
     * @return True if the shifted-KV catchup body was lowered into a retained CPU megakernel.
     */
    bool lowerRetainedCPUMTP0ShiftedKV(ComputeGraph &graph,
                                       const std::string &mtpPrefix,
                                       const std::string &layerPrefix,
                                       const std::string &embeddingReady,
                                       const std::string &kvAppendTerminal,
                                       ITPContext *tpCtx = nullptr,
                                       bool replicatedKvWeights = true);

    namespace detail
    {
        /**
         * @brief Multi-row (`2 <= seq_len <= 16`) CPU MTP0 shifted-KV megakernel lowering
         *        implemented in `RetainedCPUMTP0ShiftedKVMultiRow.cpp`.
         */
        bool lowerRetainedCPUMTP0ShiftedKVMultiRow(ComputeGraph &graph,
                                                   const std::string &mtpPrefix,
                                                   const std::string &layerPrefix,
                                                   const std::string &embeddingReady,
                                                   const std::string &kvAppendTerminal,
                                                   ITPContext *tpCtx,
                                                   bool replicatedKvWeights);
    } // namespace detail

} // namespace llaminar2
