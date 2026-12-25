/**
 * @file RetainedCPUGroupedVerifierStages.h
 * @brief Participant-local CPU single-OMP M=2..16 GroupedMTPVerifier megakernel lowering for QFN.
 *
 * Contracts each QFN GroupedMTPVerifier layer (`2 <= M <= 16`, `batch_size == 1`) on CPU
 * into persistent `CollectiveTeam` stages bounded only by explicit TP collectives, collapsing
 * ~1,250 per-op OpenMP forks/step down to ~1 retained team across the entire forward pass:
 *   1. `RetainedCPUGroupedVerifierGDNStage`: fuses optional previous HC ResidualWrite,
 *      BranchRMSNorm, TP-sharded `hc_down`/`hc_up`/`ResidualRead` (+ `hc_inject`),
 *      GDN QKV/Z/A/B, `CPUShortConvolution::forwardWithStateSnapshotsInTeam`,
 *      `CPUGatedDeltaNet::executeMergedVerifierInTeam`, GatedRMSNorm, and `ssm_out`
 *      with full CPU verifier state capture & parallel MTP publication hooks.
 *   2. `RetainedCPUGroupedVerifierQSAStage`: fuses optional previous HC ResidualWrite,
 *      BranchRMSNorm, TP-sharded `hc_down`/`hc_up`/`ResidualRead` (+ `hc_inject`),
 *      QKV + `qsa_key` + optional `qsa_query`, QGateSplit + QKNorm + RoPE,
 *      `qsa_prepare_replay` + optional `qsa_snapshot_prior` + `kv_append` +
 *      optional `qsa_retain_candidates` + `qsa_indexer` + `attention` +
 *      optional `qsa_commit_partial` + `attn_output_gate` + `wo_proj`.
 *   3. `RetainedCPUGroupedVerifierFFNStage`: fuses optional previous HC ResidualWrite,
 *      BranchRMSNorm, TP-sharded `hc_down`/`hc_up`/`ResidualRead` (+ `hc_inject`),
 *      TP-sharded multi-row router GEMV + softmax/top-k, `SharedExpertFFN`,
 *      `CPUNativeQuantisedGemmKernel::execute_moe_grouped_verifier_in_team`,
 *      and weighted route combine + `SharedExpertGate`.
 *
 * Preserves exact 0-ULP serial-M1 decode arithmetic across all 18 NativeQuantised
 * codebooks, floating weights, and AVX-512 / AVX2 / ARM64 NEON / Scalar ISAs.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;
    class ITPContext;

    /**
     * @brief Contract a participant-local CPU GroupedMTPVerifier GDN layer into one CollectiveTeam stage.
     * @return True if the region was contracted; false if the graph shape fell outside the contract.
     */
    bool lowerRetainedCPUGroupedVerifierGDN(ComputeGraph &graph,
                                            const std::string &gdnProjectionName,
                                            const std::string &previousInputBoundary,
                                            ITPContext *tpCtx = nullptr);

    /**
     * @brief Contract a participant-local CPU GroupedMTPVerifier QSA layer into one CollectiveTeam stage.
     * @return True if the region was contracted; false if the graph shape fell outside the contract.
     */
    bool lowerRetainedCPUGroupedVerifierQSA(ComputeGraph &graph,
                                            const std::string &layerPrefix,
                                            const std::string &previousInputBoundary,
                                            ITPContext *tpCtx = nullptr);

    /**
     * @brief Contract a participant-local CPU GroupedMTPVerifier FFN/MoE layer into one CollectiveTeam stage.
     * @return True if the region was contracted; false if the graph shape fell outside the contract.
     */
    bool lowerRetainedCPUGroupedVerifierFFN(ComputeGraph &graph,
                                            const std::string &layerPrefix,
                                            const std::string &previousAttentionBoundary,
                                            ITPContext *tpCtx = nullptr);

    /**
     * @brief Contract CPU PLE key/value/key_norm/gate (`1 <= M <= 16`) into one TP-sharded CollectiveTeam stage.
     * @return True if the PLE projection+gate region was contracted; false otherwise.
     */
    bool lowerRetainedCPUPLEGate(ComputeGraph &graph,
                                 const std::string &plePrefix,
                                 ITPContext *tpCtx = nullptr);

} // namespace llaminar2
