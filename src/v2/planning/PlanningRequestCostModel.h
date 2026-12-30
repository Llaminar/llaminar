/**
 * @file PlanningRequestCostModel.h
 * @brief Bounded measured request ranking shared by automatic plan and serve.
 *
 * Samples are collected once on discovery membership, never once per proposal.
 * The pure evaluator combines compiled main-forward operands, live state work
 * and topology-bound communication primitives. It is deliberately an estimate:
 * uniform routing, mean-context rooflines and conservative communication
 * composition are reported explicitly, not presented as model benchmarks.
 * Like GPUs on one original rank/NUMA owner share median compute predictions
 * over their retained raw observations; physical admission and links stay exact.
 */
#pragma once
#include "AutomaticOrchestrationPlanner.h"
#include "PlanningWeightServiceModel.h"
#include "PlanningCommunicationCost.h"
#include <unordered_map>
#include <map>
#include <span>

namespace llaminar2
{
    class AutomaticPlanningPreparation;
    struct MTPRuntimeConfig;

    /**
     * @brief Deterministic Dubhashi-Ranjan negative-association lower bound on E[max_i X_i]
     *        for disjoint whole-expert owners in an apportioned routed tier.
     * @param model_experts Total router expert population E > 0.
     * @param top_k Distinct experts chosen per token (1 <= top_k <= E).
     * @param owner_expert_counts Disjoint expert counts owned by each tier participant.
     * @param token_rows Logical routing batch size M >= 0.
     * @return Bottleneck participant expected routed rows and expected distinct experts.
     *
     * Reduces identically to uniformExpectation for single-owner tiers (P <= 1) or
     * empty tiers. Replaces the Jensen-violating max_i E[X_i] underestimate when
     * P >= 2 parallel participants hold disjoint whole experts behind a layer join.
     */
    PlanningExpertWorkExpectation planningApportionedTierMaxExpectation(
        int model_experts, int top_k,
        std::span<const int> owner_expert_counts, size_t token_rows);

    /**
     * @brief Effective MTP draft hops priced per decode token without assuming acceptance.
     * @param mtp Frozen candidate MTP policy.
     * @return Zero when disabled; exact draft_tokens in Fixed mode; explicit initial_depth
     *         or geometric center sqrt(min_depth * max_depth) in Dynamic/Observe mode.
     */
    double planningMTPDraftHopsPerToken(const MTPRuntimeConfig &mtp) noexcept;

    /**
     * @brief Full-duplex S-stripe overlap time for one D2H-then-H2D host-staged transfer (Track 85).
     * @param d2h_seconds Full-message device-to-host leg duration (>= 0).
     * @param h2d_seconds Full-message host-to-device leg duration (>= 0).
     * @param stripes Number of equal stripes S >= 1 (S == 1 is the exact serial fallback d2h + h2d).
     * @param per_stripe_overhead_seconds Optional startup/sync overhead per stripe (>= 0).
     * @return Exact `max(d, u) + min(d, u) / S + S * overhead` for S >= 2, or `d + u` for S <= 1.
     */
    double planningStripedHostTransferSeconds(
        double d2h_seconds, double h2d_seconds, int stripes,
        double per_stripe_overhead_seconds = 0.0);

    /**
     * @brief Shared NUMA-socket DDR contention floor combining CPU reads and concurrent host DMA (Track 85).
     * @return Exact `max(cpu_seconds, pcie_seconds, (cpu_memory_bytes + host_dma_bytes) / socket_ddr_bytes_per_second)`.
     */
    double planningSharedSocketDDRFloorSeconds(
        double cpu_seconds, double pcie_seconds,
        double cpu_memory_bytes, double host_dma_bytes,
        double socket_ddr_bytes_per_second);

    /**
     * @brief Capped Zipf slot-selection probability prior over E experts for top-k routing (Track 86).
     * @param expert_count Total router expert population E > 0.
     * @param top_k Distinct experts chosen per token (1 <= top_k <= E).
     * @param zipf_s Non-negative Zipf exponent s >= 0 (s == 0 yields exact uniform 1/E).
     * @return Descending probabilities summing to 1 with every p_i <= 1 / top_k.
     */
    std::vector<double> planningCappedZipfPrior(int expert_count, int top_k, double zipf_s);

    /**
     * @brief Skew-calibrated routed slot and distinct-expert expectation for an owned expert subset (Track 86).
     */
    PlanningExpertWorkExpectation planningSkewedTierExpectation(
        int expert_count, int top_k,
        std::span<const double> slot_probabilities,
        std::span<const int> owned_expert_ids,
        size_t token_rows);

    /** @brief Longest-Processing-Time (LPT) balanced expert assignment across m participants (Track 86). */
    struct PlanningLptPartitionResult
    {
        std::vector<std::vector<int>> participant_experts;
        std::vector<double> participant_masses;
        double peak_to_mean_imbalance = 1.0;
    };

    /**
     * @brief Assign experts in descending mass order to the lightest participant (Track 86).
     * @return Deterministic assignment satisfying max_i q_i <= Q/m + (1 - 1/m) * p_max.
     */
    PlanningLptPartitionResult planningLptExpertPartition(
        std::span<const double> expert_masses, int participant_count);

    /** @brief Observed or calibrated MTP accepted-prefix survival law alpha_j = P(A >= j) (Track 86). */
    struct PlanningMTPAcceptanceProfile
    {
        std::vector<double> survival_probabilities; ///< Monotone 1 >= alpha_1 >= ... >= alpha_D >= 0.

        /** @brief Construct geometric survival alpha_j = r^j for 0 <= r <= 1 and max_depth >= 0. */
        static PlanningMTPAcceptanceProfile geometric(double conditional_rate, int max_depth);

        /** @return Expected committed token emissions E_D = 1 + sum_{j=1..D} alpha_j. */
        double expectedEmissions(int draft_depth) const;
    };

    /**
     * @brief Acceptance-adjusted MTP decode time per committed token T_D = (V(D+1) + D * d) / E_D (Track 86).
     */
    double planningEffectiveMTPSecondsPerToken(
        double verify_batch_seconds, int draft_depth, double draft_hop_seconds,
        const PlanningMTPAcceptanceProfile &acceptance);

    /** @brief Optional Track 85/86 calibration bundle shared across compute and communication pricing. */
    struct PlanningRoutingCalibration
    {
        /// Optional per-expert slot probabilities (descending rank or ID order, size == E, sum == 1).
        std::vector<double> expert_slot_probabilities;
        /// Optional observed MTP acceptance survival law for effective committed-token decode pricing.
        std::optional<PlanningMTPAcceptanceProfile> mtp_acceptance;
        /// Number of independent D2H/H2D staging stripes S >= 1 (1 = serial baseline).
        int host_staging_stripes = 1;
        /// Per-stripe startup/sync overhead in seconds (>= 0) when host_staging_stripes >= 2.
        double per_stripe_overhead_seconds = 0.0;
    };

    /** @brief Immutable measured basis; no device, graph, payload or allocation owner escapes setup. */
    class PlanningRequestCostModel final
    {
    public:
        /**
         * @brief Collect bounded compute/streaming/link evidence before rank selection.
         * @param context Shared plan/serve discovery transaction with root-owned GGUF source.
         * @return Complete root-only evaluator; followers return absence after collection.
         * @throws std::exception on incomplete evidence or any sampling failure.
         *
         * There is no candidate inference warmup, learned acceptance assumption,
         * hidden retry, or replacement backend. Preparation uses the existing
         * admitted samplers and failure-atomic publication transactions.
         */
        static std::optional<AutomaticOrchestrationPlanner::Evaluate> prepare(const AutomaticPlanningPreparation &context);

        /**
         * @brief Bind the model and one authenticated complete observation set.
         * @param model Exact immutable metadata used by candidate compilation.
         * @param inventory Physical discovery identity; measurements cannot redefine locality.
         * @param weights Source-family compute and independent streaming observations.
         * @param arithmetic Dedicated FP32 proxy, not a quantized model weight rate.
         * @param communication Completed topology-bound primitive observations.
         * @throws std::invalid_argument for mismatched observer/CPU workshare identity.
         */
        PlanningRequestCostModel(PlanningModelMetadata model, ClusterInventory inventory,
            PlanningWeightServiceModel weights, PlanningKernelServiceCatalog arithmetic,
            PlanningCommunicationCost communication);

        /**
         * @brief Price an admitted candidate for the stated complete request.
         * @param candidate Exact compiled membership, TP/PP geometry and expert quotas.
         * @param workload Positive prefill/generation objective inside admitted context.
         * @return Predicted phase times and explicit assumptions, never benchmark results.
         *
         * Distinct compute endpoints overlap at a layer's join; work on one
         * endpoint is additive. Layers and PP boundaries remain dependent.
         * Communication is charged separately without crediting unproved overlap.
         * Single-device plans have exactly zero interconnect demand. The model
         * never credits future migration or MTP acceptance without evidence.
         */
        OrchestrationCostEstimate evaluate(const AdmittedOrchestrationCandidate &candidate,
            const OrchestrationPlanningWorkload &workload) const;

        /**
         * @brief Price an admitted candidate with optional Track 85/86 routing, striping, and MTP acceptance calibration.
         */
        OrchestrationCostEstimate evaluateCalibrated(const AdmittedOrchestrationCandidate &candidate,
            const OrchestrationPlanningWorkload &workload,
            const PlanningRoutingCalibration &calibration) const;

    private:
        /** @brief Request-local estimate and protocol qualifications, never a persistent runtime ledger. */
        struct InvocationCost;
        /** @return One phase invocation using live rows/context and compiled ownership.
         * @param concurrent_seats Number of independent serving seats sharing the flattened @p rows (>= 1).
         *        Shared weight/communication work runs over @p rows while per-seat KV/recurrent state scales by @p concurrent_seats.
         */
        InvocationCost invocation(const AdmittedOrchestrationCandidate &candidate,
            PlanningMainForwardPhase phase, int rows, double context,
            const PlanningRoutingCalibration *calibration = nullptr,
            int concurrent_seats = 1) const;
        /** @return One batched (or M=1) MTP draft-hop invocation on admitted tail-stage participants. */
        InvocationCost mtpDraftHopInvocation(const AdmittedOrchestrationCandidate &candidate,
            double context, int concurrent_seats = 1) const;
        /** @return Source-native or canonically promoted bytes for logical parameter reads only. */
        double parameterBytes(const PlanningWeightOperand &weight) const;
        /** @return Qualified FP32/streaming roofline for explicitly supplied non-weight work. */
        double scalarSeconds(int rank, DeviceId device, int rows, double operations, double bytes) const;
        /** @brief Evaluate identical local work against same-class measured services; CPU and unknown classes stay exact.
         * @param rank Original authenticated discovery owner, never execution rank.
         * @param device Actual admitted endpoint whose immutable cohort supplies compute evidence.
         * @param estimate Complete same-family/precision/geometry prediction at its authenticated original rank/device.
         * @return Median prediction, not a synthesized or aliased endpoint measurement.
         */
        double medianSeconds(int rank,DeviceId device,const std::function<double(int,DeviceId)> &estimate) const;
        /** @brief Build immutable like-GPU classes from actual inventory and authenticated streaming observers. */
        void prepareComputeCohorts();
        std::map<std::pair<int,DeviceId>,std::vector<DeviceId>> compute_cohorts_;
        std::string compute_cohort_evidence_;
        PlanningModelMetadata model_;
        ClusterInventory inventory_;
        PlanningWeightServiceModel weights_;
        PlanningKernelServiceCatalog arithmetic_;
        PlanningCommunicationCost communication_;
        std::unordered_map<std::string, double> source_bytes_per_element_;
    };
}
