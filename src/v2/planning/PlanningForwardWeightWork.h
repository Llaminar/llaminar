/**
 * @file PlanningForwardWeightWork.h
 * @brief Phase-specific main-forward operands from compiled participant ownership.
 *
 * Physical residency is not execution work: retained MTP predictors, expert
 * replicas and alternate decode weights must not all be charged to every row.
 * This metadata-only projection keeps ordinary projections, embedding lookups,
 * non-projection parameters and complete routed experts distinct. It is an operand
 * inventory, not an execution DAG, allocation ledger or measured latency.
 */
#pragma once
#include "planning/WeightShardGeometry.h"
#include "loaders/PreparedWeightRepresentationContract.h"
#include "execution/moe/MoEExpertProjectionOwnership.h"
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace llaminar2
{
    class AdmittedOrchestrationCandidate;
    class PlanningModelMetadata;
    class MoEExpertShardCohort;

    /** @brief Main-model invocation; retained sidecar capacity is not another phase. */
    enum class PlanningMainForwardPhase { Prefill, Decode };

    /** @brief Semantic work family, shared by operand compilation and representative sampling. */
    enum class PlanningOrdinaryWeightKind { Projection, Router, Embedding, NonProjection, ExternalLookup, Unclassified };
    /** @return Work family for the original role and exact model-owned operand. Unknowns stay explicit. */
    PlanningOrdinaryWeightKind planningOrdinaryWeightKind(WeightRole role, std::string_view source = {}) noexcept;

    /** @return Whether the operand belongs only to the final PP stage; HC remains replicated within that stage. */
    bool planningTerminalWeight(WeightRole role, int layer, std::string_view source = {}) noexcept;
    /**
     * @brief Retain actual live projection rows independently from terminal stage placement.
     * @param role Original semantic source role, not a source format or residency count.
     * @param rows Positive live main-forward token rows.
     * @param source Exact operand for the DeepSeek-V4 terminal mixer after row selection.
     * @return One compact norm/head or selected mixer row; QFN terminal HC still consumes all rows.
     * @throws std::invalid_argument for nonpositive live rows.
     */
    int planningWeightInvocationRows(WeightRole role, int rows, std::string_view source = {});

    /** @brief A source operand and its canonical prepared scalar representation. */
    struct PlanningWeightOperand
    {
        std::string source_name;
        WeightRole role;
        int layer;
        std::string source_format;
        ModelPreparedWeightRepresentation representation;
        WeightShardGeometry geometry;
        FloatingActivationOperandPrecision operand_precision = FloatingActivationOperandPrecision::Native; ///< Immutable observed arithmetic family.

        /** @return Actual runtime scalar/codebook label, not an assumed source format. */
        std::string_view executionFormat() const noexcept
        {
            return representation == ModelPreparedWeightRepresentation::FP32
                ? std::string_view{"F32"} : representation == ModelPreparedWeightRepresentation::FP16
                    ? std::string_view{"F16"} : std::string_view{source_format};
        }
    };

    /** @brief One ordinary projection; actual fused scheduling remains graph-owned. */
    struct PlanningProjectionWeight { PlanningWeightOperand weight; };
    /** @brief Router projection/top-k service, not the ordinary GEMM kernel family. */
    struct PlanningRouterWeight { PlanningWeightOperand weight; };
    /** @brief Indexed embedding access, never vocabulary-sized GEMM work per token. */
    struct PlanningEmbeddingWeight { PlanningWeightOperand weight; };
    /** @brief Norm, gate, bias or recurrent parameter; no GEMM shape is implied. */
    struct PlanningNonProjectionWeight { PlanningWeightOperand weight; };
    /** @brief Explicitly unresolved semantics; a cost consumer must not price this as zero. */
    struct PlanningUnclassifiedWeight { PlanningWeightOperand weight; };
    using PlanningOrdinaryWeightWork = std::variant<PlanningProjectionWeight, PlanningRouterWeight,
        PlanningEmbeddingWeight, PlanningNonProjectionWeight, PlanningUnclassifiedWeight>;

    /** @brief How a participant issues owned projections in this graph phase. */
    enum class PlanningExpertExecution
    {
        OwnedExperts, ///< One owner executes each selected expert in its admitted quota.
        ReplicatedExperts, ///< Every replica executes the same selected experts; no division by TP degree.
        BalancedReplicaAssignment, ///< Prefill assigns whole experts among eligible complete replicas.
    };

    /**
     * @brief Explicit uniform-routing prediction, not observed traffic or allocated storage.
     *
     * Tokens independently choose K distinct experts uniformly from E. Complete
     * replicas are charged independently; an assigned-replica phase additionally
     * assumes balanced expert assignment, not measured LLEP/histogram behavior.
     * Expectations may be fractional even though each real invocation is integral.
     */
    struct PlanningExpertWorkExpectation
    {
        double routed_rows;
        double nonempty_experts;
    };

    /** @brief Validated phase-specific ownership, separate from physical copy accounting. */
    class PlanningExpertExecutionShare final
    {
    public:
        /**
         * @brief Bind one tier's expert population to its actual execution semantics.
         * @param execution Resolved graph-phase policy; never inferred from device count.
         * @param experts Population eligible on this participant, possibly zero.
         * @param assignment_participants Assignment degree only for BalancedReplicaAssignment;
         *        other policies require one because their eligible population is already local.
         */
        PlanningExpertExecutionShare(PlanningExpertExecution execution, int experts,
            int assignment_participants = 1, int tier_index = -1);
        /** @return Graph-phase semantics, including whether balance is only an assumption. */
        PlanningExpertExecution execution() const noexcept { return execution_; }
        /** @return Eligible complete experts, not tensor elements or physical byte capacity. */
        int experts() const noexcept { return experts_; }
        /** @return Explicit assignment divisor; replicated decode always returns one. */
        int assignmentParticipants() const noexcept { return assignment_participants_; }
        /** @return Original logical tier coordinate (-1 when unbound to a multi-tier overlay). */
        int tierIndex() const noexcept { return tier_index_; }
        /**
         * @brief Expected complete expert rows/calls under a declared uniform top-k model.
         * @param model_experts Positive total router population E.
         * @param top_k Distinct experts selected by each token, in [1,E].
         * @param token_rows Logical rows in one routing batch, including zero for no work.
         * @return E[rows] and E[nonempty experts], with stable small-probability arithmetic.
         *
         * The call count is not K times T: repeated selections of one expert form
         * one grouped invocation. No histogram, migration benefit, independent
         * expert selections within a token, or MTP acceptance is invented here.
         */
        PlanningExpertWorkExpectation uniformExpectation(int model_experts, int top_k, size_t token_rows) const;
    private:
        PlanningExpertExecution execution_;
        int experts_, assignment_participants_;
        int tier_index_ = -1;
    };

    /** @brief A physical participant in an original logical expert shard cohort. */
    struct PlanningRoutedShardWork
    {
        int tier_index; ///< Original logical tier coordinate.
        std::shared_ptr<const MoEExpertShardCohort> cohort; ///< Capacity-bound source and ordered membership.
        std::size_t member; ///< Original coordinate within that cohort.
    };

    /**
     * @brief Source FFN geometry and projection-specific work at a routed layer.
     *
     * Each operand describes exactly one expert, independent of resident copies.
     * Routing multiplies invocation rows using a separately declared distribution;
     * capacity quotas are neither observed hotness nor per-token expert traffic.
     */
    struct PlanningRoutedExpertWeightWork
    {
        int layer;
        int expert_count;
        int routes_per_token;
        std::array<PlanningWeightOperand, 3> gate_up_down;
        std::vector<PlanningExpertExecutionShare> execution_shares; ///< Distinct logical tier bindings on this endpoint.
        std::optional<PlanningRoutedShardWork> shard_work; ///< Present for an original jointly owned tensor shard.
        std::optional<MoEExpertProjectionOwnership> projection_ownership; ///< Borrowed-by-value admitted layout; absent for whole FFNs.

        /** @return Sum of owner-local populations; fixed down slices are priced separately. */
        PlanningExpertWorkExpectation uniformExpectation(size_t token_rows) const;
        /**
         * @brief Resolve one invoked matrix through the admitted preparation contract.
         * @param role Gate, up or down; unrelated weight roles are rejected.
         * @return One local matrix, preserving its complete K and source format.
         * @throws std::exception for incompatible source/ownership geometry.
         */
        WeightShardMatrix projectionMatrix(WeightRole role) const;
        /**
         * @brief Price the routing population actually consumed by one projection.
         * @param role Gate, up or down.
         * @param token_rows Logical routing rows, including zero.
         * @return Owner-local expectation for movable projections; all router
         *         experts for a fixed output slice, even at zero gate/up quota.
         */
        PlanningExpertWorkExpectation projectionExpectation(WeightRole role, size_t token_rows) const;
    };

    /** @brief Exact rank/device ownership and phase-selected model operands. */
    struct PlanningParticipantWeightWork
    {
        int execution_rank;
        int discovery_rank;
        DeviceId device;
        int first_layer;
        int last_layer;
        int activation_rows;
        std::vector<PlanningOrdinaryWeightWork> ordinary;
        std::vector<PlanningRoutedExpertWeightWork> routed;
    };

    /**
     * @brief Compile main-forward weight work without loading any tensor payload.
     * @param model Same immutable model descriptor used for candidate admission.
     * @param candidate Successfully admitted compiler output, not a raw topology string.
     * @param phase Select the installed prefill or serial-decode weight authority.
     * @return Participant-local operands, preserving both rank namespaces.
     * @throws std::exception for missing matrix geometry, incomplete expert triplets
     *         or inconsistent compiled ownership. Unknown roles remain explicit.
     *
     * Attention/KV/GDN arithmetic, collectives, MTP acceptance, execution order and
     * fused overlap are deliberately not invented here. A complete cost evaluator
     * must additionally price those graph operations and its routing assumptions.
     * Original roles and layer indices are retained by the immutable source;
     * participant compilation visits globals and owned layers without reparsing
     * tensor names or scanning unowned model layers.
     */
    std::vector<PlanningParticipantWeightWork> compilePlanningForwardWeightWork(
        const PlanningModelMetadata &model, const AdmittedOrchestrationCandidate &candidate,
        PlanningMainForwardPhase phase);

    /**
     * @brief Compile one M=1 MTP draft-hop weight work inventory on tail-stage participants.
     * @param model Same immutable model descriptor used for candidate admission.
     * @param candidate Successfully admitted compiler output carrying MTP sidecar policy.
     * @return One entry per admitted device plan in candidate order; non-tail
     *         participants carry empty ordinary and routed operand lists.
     * @throws std::exception for missing matrix geometry, incomplete expert triplets
     *         or inconsistent compiled predictor ownership.
     *
     * Kept separate from @ref compilePlanningForwardWeightWork so main-forward
     * accounting never conflates retained sidecar weights with main-model layers.
     * Honors exact admitted @ref MTPSidecarDensePolicy, terminal head sharding,
     * and routed-expert tier ownership (including cross-tier overlays).
     */
    std::vector<PlanningParticipantWeightWork> compilePlanningMTPDraftHopWork(
        const PlanningModelMetadata &model, const AdmittedOrchestrationCandidate &candidate);
}
