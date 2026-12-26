/**
 * @file WorkspaceMemoryEstimator.h
 * @brief Declares pre-allocation workspace sizing from model and graph geometry.
 *
 * These estimates run before device graph construction. They must therefore
 * contain every geometry term that can affect the later exact workspace-family
 * plan; under-estimation can consume VRAM with weights and persistent state
 * before the graph allocator has a chance to publish its stable buffers.
 */

#pragma once
#include "backends/DeviceId.h"
#include "kernels/common/NativeTileCompletion.h"
#include "backends/CPUExecutionGeometry.h"
#include "execution/config/RuntimeConfig.h"
#include "planning/ModelMemoryProfile.h"
#include "execution/moe/RoutedProjectionWorkspaceOwnership.h"
#include "planning/WeightMemoryEstimator.h"
#include "kernels/attention/AttentionExecutionPolicy.h"
#include "kernels/common/QuantizedActivationOperandPrecision.h"
#include "config/GDNProjectionArithmeticPolicy.h"
#include "config/MoERouterArithmeticPolicy.h"
#include <cstddef>
#include <optional>
#include "execution/compute_stages/stages/GDNLiveStateWorkspaceContract.h"
#include "execution/compute_stages/stages/GDNSpeculativeWorkspaceContract.h"

namespace llaminar2
{
class MoEExpertProjectionOwnership;
class PlanningTensorIndex;
namespace deepseek4 { class DSparkCPUWorkspacePlan; }
/** @brief Every environment-selected arithmetic/attention input consumed by canonical workspace quoting. */
struct WorkspacePlanningPolicy {
    GDNProjectionArithmetic gdn_projection_arithmetic;
    MoERouterArithmetic moe_router_arithmetic;
    int cuda_fa2_q_warp_groups, cuda_fa2_hd256_pv_warps, cuda_fa2_tile_kv;
    /** @return Current public policy snapshot; query bodies never reread global selectors. */
    static WorkspacePlanningPolicy current();
    bool operator==(const WorkspacePlanningPolicy &) const = default;
};

/**
 * @brief Immutable graph and device geometry used by workspace admission.
 *
 * Every field is known before weight preparation. Keeping the record typed is
 * important: resident graph rows and full KV-cache capacity affect different
 * workspace families, while physical SM/CU count participates in the exact
 * capture-time attention policy.
 */
struct WorkspaceMemoryGeometry
{
    std::shared_ptr<const PlanningTensorIndex> source_tensor_index; ///< Exact immutable source owner, never another ledger.
    DeviceId device = DeviceId::invalid(); ///< Participant being admitted.
    /**
     * CUDA SMs, ROCm CUs, or configured physical-core CPU workers.
     * This is execution parallelism, not the host's SMT thread count.
     */
    int device_compute_units = 0;
    std::optional<ObservedCUDAArchitecture> observed_cuda; ///< Original member used for DeepSeek-V4 scratch selection.
    CPUExecutionGeometry cpu_execution; ///< Exact participant cache/ISA observation for CPU admission.
    int batch_size = 1; ///< Ordinary/prefill graph batch, independent of verifier request capacity.
    MoEGateUpPublicationPolicy gate_up_publication=MoEGateUpPublicationPolicy::Staged; ///< Same explicit ordinary-M1 publication policy as the declared native local stage.
    MoEDownPublicationPolicy down_publication=MoEDownPublicationPolicy::Staged; ///< Exact ordinary-M1 down/route completion policy declared by the local stage.
    /** Maximum authored ordinary output demand; independent of retained MTP. */
    OrdinaryTerminalProjectionCapacity ordinary_terminal_projection;
    int resident_graph_rows = 1; ///< Largest token-row capture bucket.
    int max_context_rows = 1; ///< Stable KV-cache capacity in token rows.
    bool owns_embedding = false; ///< Participant publishes token-ID state.
    int shard_index = 0; ///< Zero-based participant index in the TP group.
    bool has_exact_tensor_parallel_assignment = false; ///< Local ranges below are authoritative.
    int local_d_ff = 0; ///< Dense FFN output width owned locally.
    int local_d_ff_start = 0; ///< First global dense-FFN column owned locally.
    std::optional<int> native_shared_ffn_width; ///< Exact source axis for an explicitly native shared assignment.
    int local_query_head_start = 0; ///< First global query head owned locally.
    int local_query_heads = 0; ///< Exact participant-local query heads.
    int local_kv_head_start = 0; ///< First global KV head owned locally.
    int local_kv_heads = 0; ///< Exact participant-local KV heads.
    int local_vocab_start = 0; ///< First global vocabulary row owned locally.
    int local_vocab = 0; ///< Exact participant-local vocabulary rows.
    int first_layer = 0; ///< First model layer owned by this participant.
    int last_layer = -1; ///< Last model layer owned by this participant.
    int total_shards = 1; ///< Tensor-parallel degree for local dimensions.
    /**
     * Original native LocalTP prefill-to-replicated-decode handoff. Presence
     * comes from the continuation's explicit phase policy, local collective and
     * linked primary assignment; full maximum workspace widths never infer it.
     * Its named per-layer banks coexist with ordinary scratch and are separate
     * from kernel-owned live recurrent state. CPU/non-native/no-prefill is absent.
     */
    std::optional<gdn_live_state_workspace::Geometry> gdn_live_state_handoff;
    bool apportioned_routed_experts = false; ///< Experts are whole-owner slices, not TP slices.
    /// Stationary TensorSharded CUDA QFN lowers every routed/GDN/QSA layer into persistent megakernels.
    bool cuda_qfn_persistent_megakernels = false;
    /// TensorSharded ROCm QFN lowers every routed/GDN/QSA layer into persistent megakernels.
    bool rocm_qfn_persistent_megakernels = false;
    /**
     * @brief Whether backend dispatch may be queried on this local device.
     *
     * CUDA NativeQuantised prefill scratch depends on the launch policy selected
     * for the concrete GPU. Metadata-only and remote-device estimates leave
     * this false and retain the conservative device-free envelope. Runtime
     * admission sets it only after the local backend context exists, allowing
     * the estimator to consume the exact same codebook-aware workspace
     * contract as the production kernel without making Unit tests require a
     * GPU.
     */
    bool runtime_device_policy_available = false;
    /**
     * Largest flattened grouped-verifier shape retained beside the main graph.
     * Zero means no MTP graph family is materialized on this participant.
     */
    int mtp_target_query_rows = 0;
    /** Requests keep their KV in serving pages. The predictor of such a CPU participant drafts from all logits. */
    bool paged_serving_state = false;
    /** Requests keep recurrent state in the seats of a GPU serving session. The session prices the traces of verified rows, and no graph keeps a rollback bank for each row. */
    bool seat_recurrent_state = false;
    /**
     * Exact generation request capacity from DevicePlanConfig, independent of
     * the prefill batch. GPU verifier flat rows must partition it exactly.
     */
    int generation_request_capacity = 1;
    /**
     * Explicit typed GPU retained workspace contribution for prerequisite
     * planning/tests. Production builders leave this absent until one shared
     * stage/planner policy is qualified; absence retains legacy row snapshots.
     * This is not a CLI policy, inferred fallback or second geometry ledger.
     */
    std::optional<gdn_workspace::GPURetainedRecurrenceWorkspace> gpu_gdn_retention;
    /**
     * Exact admitted dense/cache layout of an authenticated QFN predictor.
     * Null preserves existing non-QFN pricing; QFN MTP requires this value
     * before any BOM contribution. Source presence never implies replication.
     */
    std::optional<MTPShiftedKVHeadLayout> mtp_dense_layout;
    /** Terminal projection ownership retained by the MTP graph family. */
    MTPTerminalLogitsLayout mtp_terminal_logits_layout =
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
    /** Explicit graph publication; only a native local gather owns transpose scratch. */
    MTPTerminalLogitsCollective mtp_terminal_logits_collective =
        MTPTerminalLogitsCollective::None;
    /**
     * @brief Flattened token capacity of a retained local sparse-expert graph.
     *
     * Presence declares compact-route execution alongside the continuation,
     * independently of tensor sharding or weight placement. Each token can
     * produce top-k expert rows. The value already includes request batches
     * and may differ from the dense prefill bucket; never multiply it by batch
     * size again. Absence leaves an ordinary continuation's direct MoE rows
     * unchanged. Expert-only endpoints derive their token capacity from the
     * ordinary graph geometry when no explicit compact capacity is supplied.
     */
    std::optional<int> compact_routed_expert_token_rows;
    deepseek4::CountedRoutedArithmetic deepseek_v4_resolved_routed_prefill_arithmetic =
        deepseek4::CountedRoutedArithmetic::ExactQ8;
    int deepseek_v4_grouped_routed_intermediate = 0; ///< Admitted original local routed interval width, not shared F.
    RoutedProjectionWorkspaceOwnership routed_projection_workspace =
        RoutedProjectionWorkspaceOwnership::IncludesGenericProjections;
    TensorType attention_kv_format = TensorType::FP32; ///< Actual native attention operands.
    attention::AttentionVisibilityPolicy attention_visibility =
        attention::AttentionVisibilityPolicy::General; ///< Model schema's immutable visibility.
    /// Frozen QFN HC-up arithmetic, shared with exact stage workspace declarations.
    QuantizedActivationOperandPrecision qfn_hc_up_activation = kDefaultQwen4ExpHCUpActivation;
    /// Frozen QFN GDN-output activation arithmetic; independent of HC and alpha/beta.
    QuantizedActivationOperandPrecision qfn_gdn_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
    /// Frozen main-only QFN FA-output correction; predictor, HC and GDN remain independent.
    QuantizedActivationOperandPrecision qfn_fa_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
    /// Frozen original-main GDN QKV correction; independent of Z, alpha/beta and output projection.
    QuantizedActivationOperandPrecision qfn_gdn_qkv_activation = QuantizedActivationOperandPrecision::SingleQ8;
    /** Actual graph-owned global source uses, projected from the same weight BOM.
     * Retained verifier rows do not grant an earlier PP stage a predictor or head.
     * Standalone callers retain the historical complete-model scope explicitly. */
    WeightComponentScope weight_components = WeightComponentScope::EmbeddingAndTerminal;

    /** Original paired CPU declaration; absent for every ordinary or independently sharded family. */
    std::shared_ptr<const deepseek4::DSparkCPUWorkspacePlan> dspark_cpu_workspace;
    WorkspacePlanningPolicy planning_policy = WorkspacePlanningPolicy::current();
    bool operator==(const WorkspaceMemoryGeometry &) const = default;
};

class WorkspaceMemoryEstimator
{
public:
    /**
     * @brief Project a source operand onto the declared graph's workspace consumers.
     * @param tensor Canonical tensor role and model-global source layer.
     * @param profile Complete metadata, including dormant or other-stage sources.
     * @param geometry Actual main interval, global component scope and retained row geometry.
     * @return Whether this graph constructs a workspace consumer of the source.
     * @throws std::invalid_argument For an invalid global component scope.
     */
    [[nodiscard]] static bool ownsProjectionSource(const TensorSizeInfo &tensor,
        const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry);

    /** @return Whether this admitted graph uses generic CUDA quantized projection scratch for this source. */
    [[nodiscard]] static bool ownsGenericCUDAQuantizedProjectionSource(const TensorSizeInfo &tensor,
        const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry);

    /** @return The named generic CUDA quantized projection component, before other family owners. */
    [[nodiscard]] static size_t genericCUDAQuantizedProjectionBytes(
        const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry);

    /**
     * @brief Estimate dense kernel workspace from explicit dimensions.
     *
     * GPU devices reserve graph-stable GEMM, terminal projection, and
     * quantization scratch. This legacy dimensional overload lacks CPU
     * attention/head/worker geometry and therefore returns zero for CPU; use
     * the model-aware overload for production CPU admission.
     *
     * @param batch_size Maximum simultaneously admitted request count.
     * @param max_seq_len Maximum rows resident in one captured graph.
     * @param d_model Hidden width.
     * @param d_ff Local dense FFN intermediate width.
     * @param vocab_size Terminal projection width.
     * @param device Planned execution device.
     * @return Required pre-allocation reserve in bytes.
     */
    static size_t estimate(
        int batch_size,
        int max_seq_len,
        int d_model,
        int d_ff,
        int vocab_size,
        DeviceId device
    );

    /**
     * @brief Estimate the production graph-family workspace from GGUF geometry.
     *
     * In addition to dense requirements, this overload accounts for hybrid
     * recurrent scratch and exact backend-specific MoE workspace declarations.
     * A positive `mtp_target_query_rows` also reserves a second compact graph
     * envelope. Main prefill and grouped-verifier/MTP graphs are event-ordered,
     * but their stable workspace names and initialize-once publications are not
     * fully aliasable. Hybrid models use the same exact GDN rollback-state
     * contract as their graph stages, add every per-layer slot bank, and share
     * only the larger serial transient envelope. Non-hybrid models retain the
     * conservative sum of independently complete envelopes.
     * Declared MoE models with incomplete routing geometry are rejected because
     * silently returning a dense-only estimate would permit a late VRAM failure.
     *
     * @param profile Parsed model geometry and tensor inventory.
     * @param geometry Exact graph, placement, and physical-device geometry.
     * @return Required pre-allocation reserve in bytes.
     * @throws std::runtime_error when declared MoE geometry is incomplete or
     *         the requested row envelope cannot be represented safely.
     */
    static size_t estimate(
        const ModelMemoryProfile& profile,
        const WorkspaceMemoryGeometry& geometry);

    /**
     * @brief RoPE workspace contribution that estimate() adds for one participant.
     * @param profile Parsed model geometry; zero without a full-attention layer.
     * @param geometry Participant device, rows and owned layer interval.
     * @return GPU publication buffers, or the CPU angle planes for the largest
     *         graph invocation's rows at the effective rotated width.
     */
    static size_t ropeWorkspaceBytes(
        const ModelMemoryProfile& profile,
        const WorkspaceMemoryGeometry& geometry);

    /**
     * @brief Live calibration envelope for one original resident GPU expert.
     * @param profile Original stacked expert metadata; its expert count is not rewritten.
     * @param geometry Exact physical device and owned model-layer interval.
     * @return Shared named workspace for the actual decode/prefill/verifier probe rows.
     * @throws std::invalid_argument For incomplete source metadata or a non-GPU owner.
     */
    static size_t estimatePreparedExpertService(
        const ModelMemoryProfile& profile,
        const WorkspaceMemoryGeometry& geometry);
    /**
     * @brief Compile prepared-service workspace for one original GPU F fragment.
     * @param profile Original complete source metadata and native codebooks.
     * @param geometry Actual GPU and original owned model-layer interval.
     * @param original_fragment Original gate/up N and down K ownership.
     * @return Exact serial-phase workspace union for one route over this member.
     * @throws std::invalid_argument For foreign source axes, device or arithmetic.
     */
    static size_t estimatePreparedExpertService(const ModelMemoryProfile& profile,
        const WorkspaceMemoryGeometry& geometry,const MoEExpertProjectionOwnership& original_fragment);


    /**
     * @brief Compile the fixed decode/prefill startup witness with the live kernel formulas.
     * @param profile Original source expert projection metadata.
     * @param geometry Exact GPU owner and owned source-layer interval.
     * @return Stable-name workspace union for the two measured startup phases.
     * @throws std::invalid_argument For missing expert metadata or a non-GPU owner.
     */
    static size_t estimateStartupExpertService(const ModelMemoryProfile &profile,const WorkspaceMemoryGeometry &geometry);

    /**
     * @brief Estimate one sparse ExpertOverlay endpoint's invocation workspace.
     *
     * This covers both legal endpoint graph forms without charging terminal
     * projection, attention, or other continuation-only graph names. A mapped
     * node-local follower executes the router-shaped `(rows, top_k)` graph
     * directly, while a host-boundary follower compacts routes to
     * `(rows * top_k, 1)`. Both variants can remain retained in one admitted
     * family, so preflight prices their exact merged workspace names.
     *
     * @param profile Parsed MoE geometry.
     * @param geometry Exact graph and participant geometry.
     * CPU endpoints retain their canonical SwiGLU input tile; their separate
     * grouped tensor bank remains owned by the sparse arena's BOM.
     * @return Required graph-stable or CPU invocation workspace bytes.
     * @throws std::runtime_error for incomplete MoE geometry or invalid devices.
     */
    static size_t estimateRoutedExpertParticipant(
        const ModelMemoryProfile& profile,
        const WorkspaceMemoryGeometry& geometry);
    /** @brief Price the same CPU invocation contract for one original source-native F fragment.
     * @param profile Unmodified original model/source metadata, including complete expert E.
     * @param geometry Existing exact CPU rows/worker policy.
     * @param original_projection Checked original source N/K and exact member F interval.
     * @return The same kernel-owned workspace union, using role-local N/K without a compact profile shadow.
     * @throws std::invalid_argument For non-CPU, foreign source or non-fragment ownership.
     */
    static size_t estimateRoutedExpertParticipant(const ModelMemoryProfile& profile,
        const WorkspaceMemoryGeometry& geometry,const MoEExpertProjectionOwnership& original_projection);
};

} // namespace llaminar2
