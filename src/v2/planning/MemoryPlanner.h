/**
 * @file MemoryPlanner.h
 * @brief Typed admission contracts for model, graph, and routed-expert memory.
 *
 * The planner supplies typed allocation bills to PhysicalMemoryAuthority; it
 * does not carry a parallel live ledger. Its device configuration records model
 * placement separately from rank-local collective ownership, as well as the
 * lifetime topology of graph-stable routed-expert buffers, allowing
 * captured serial graph families to share storage without under-admitting
 * concurrent graph families.
 * CPU serial storage declarations survive admission and runtime projection.
 */

#pragma once

#include "collective/RankOrderedNativeResources.h"
#include "planning/PlanningNativeContextEvidence.h"
#include "loaders/NativeWeightLoadStaging.h"
#include "backends/NativeGraphObjectGeometry.h"
#include "backends/NativeOrderingEventBudgetProjection.h"
#include "backends/CPUExecutionGeometry.h"
#include "planning/MemoryPlan.h"
#include "execution/moe/RoutedProjectionWorkspaceOwnership.h"
#include "execution/moe/GPUExpertIntermediateTiling.h"
#include "planning/ModelMemoryProfile.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "planning/GraphSnapshotMemoryCapacity.h"
#include "planning/PipelineTransferMemory.h"
#include "planning/ServingPoolShape.h"
#include "backends/PeerAccessCoverage.h"
#include "backends/PhysicalMemoryBacking.h"
#include "planning/WeightMemoryEstimator.h"
#include "planning/KVCacheMemoryEstimator.h"
#include "backends/DeviceId.h"
#include "kernels/common/QuantizedActivationOperandPrecision.h"
#include "kernels/common/NativeTileCompletion.h"
#include "config/CollectiveBackendType.h"
#include "config/TensorParallelConfig.h"
#include "execution/config/GPUServingSelection.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/mtp/MTPGraphOwnerPlan.h"
#include "execution/mtp/MTPWeightManifest.h"
#include "execution/mtp/OrdinaryGenerationGraphPlan.h"
#include "loaders/PreparedWeightAdmission.h"
#include "planning/ImmutableRowTablePlacementPlanner.h"
#include "loaders/GPUVramPreflight.h"

#include <optional>
#include <limits>
#include <span>
#include <stdexcept>
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
struct GPUServingAttention;
struct GPUServingGeometry;
struct PagedKVInstancePlan;

class PlanningTensorIndex;
namespace deepseek4 { class DSparkCPUColdExecutionRequirements; class DeepSeekV4DSparkCUDAColdRequirements; }
class IMPIContext;
struct MoERoutedExpertPlacementPlan;

    class RetainedHostServiceDeclarations;
class RetainedHostServiceBudgetProjection;
struct ClusterInventory;
class DeviceCountedAllGatherTopology;

namespace test {struct MemoryPlannerOrderingReplayAccess;}


/** @brief Persistent execution state owned by one planned device. */
enum class DeviceExecutionMemoryRole
{
    /** Full continuation graph: KV, recurrent state, activations, and workspaces. */
    ContinuationGraph,
    /** Sparse routed-expert endpoint: no attention/KV/recurrent authority. */
    RoutedExpertParticipant,
};

/**
 * @brief Additional persistent weight authorities retained beside the primary graph view.
 *
 * Phase-split execution can keep a tensor-parallel prefill set and a second
 * fully replicated decode set alive at the same time. Naming that second set
 * explicitly prevents capacity planners from treating it as transient upload
 * staging or overlooking it because the primary view already contains the
 * same logical tensors in a different physical layout.
 */
enum class AdditionalPersistentWeightSet
{
    /** Full non-routed dense/shared/global decode view on each TP participant. */
    ReplicatedDenseDecode,
    /** Full-vocabulary embedding retained beside the primary TP shard. */
    MirroredDecodeEmbedding,
    /** Full-vocabulary MTP terminal head retained beside the primary TP shard. */
    MirroredMTPTerminalHead,
    /** Learned MTP predictor replica with explicit routed-parent authority. */
    ReplicatedMTPSidecarDense,
};

/**
 * @brief Resolve extra persistent sets implied by one dense execution policy.
 * @param policy Declarative dense/shared execution policy.
 * @param tensor_parallel_degree Number of participants in the primary view.
 * @param mtp Complete retained MTP graph and weight-placement policy. A
 *        mirrored terminal policy applies to the serial decode oracle even
 *        when MTP execution is disabled; a replicated predictor is retained
 *        whenever the graph-capacity envelope exists.
 * @return Complete, duplicate-free list of additional physical weight sets.
 * @throws std::logic_error if topology has not resolved the terminal-head policy.
 */
[[nodiscard]] inline std::vector<AdditionalPersistentWeightSet>
resolveAdditionalPersistentWeightSets(
    DenseParallelPolicy policy,
    int tensor_parallel_degree,
    const MTPRuntimeConfig &mtp)
{
    const bool mirrored_mtp_head =
        mtpTerminalHeadIsMirrored(mtp.terminal_head_policy);
    const bool replicated_mtp_sidecar =
        mtpSidecarDenseIsReplicated(mtp.sidecar_dense_policy);
    if (tensor_parallel_degree <= 1)
        return {};
    if (denseParallelPolicyReplicatesDecode(policy))
        return {AdditionalPersistentWeightSet::ReplicatedDenseDecode};

    std::vector<AdditionalPersistentWeightSet> sets;
    if (denseParallelPolicyMirrorsDecodeEmbedding(policy))
    {
        sets.push_back(
            AdditionalPersistentWeightSet::MirroredDecodeEmbedding);
    }
    if (mirrored_mtp_head)
    {
        sets.push_back(
            AdditionalPersistentWeightSet::MirroredMTPTerminalHead);
    }
    if (retainsMTPGraphCapacity(mtp) && replicated_mtp_sidecar)
    {
        sets.push_back(
            AdditionalPersistentWeightSet::ReplicatedMTPSidecarDense);
    }
    return sets;
}

/**
 * @brief Ownership topology for compact local-expert route tensors.
 *
 * A conventional graph retains one compact packet per participating layer.
 * Qwen ExpertOverlay instead declares a serial graph family: decode, prefill,
 * and verifier roles are explicitly ordered, so one immutable packet arena per
 * local participant is sufficient.  The planner must receive this typed fact
 * rather than inferring it from a device or model name.
 */
enum class RoutedExpertCompactBufferLifetime
{
    /** Each participating model layer owns a distinct graph-stable packet. */
    PerLayerGraphOwned,
    /** One graph-stable packet is shared by each serial local participant. */
    SerialFamilyPerParticipant,
    /** Native intermediate-shard graph has no separate compact endpoint packet. */
    NoCompactEndpoint,
};

/**
 * @brief Exact retained native forward-executable inventory for one device.
 *
 * Native CUDA/HIP graph executables own opaque driver allocations outside the
 * tensor and workspace arenas. The prefill ladder is capacity-dependent, while
 * decode and restored-prefix bridge executables are fixed members. Keeping the
 * two counts typed lets resident-row admission price the same family that setup
 * will later materialize without guessing from a model or backend name.
 */
struct CapturedServingGraphMemoryInventory
{
    /** Configured prefill bucket boundaries before resident-row clamping. */
    std::vector<int> prefill_bucket_rows;
    /** Complete forward executables retained independently of prefill rows. */
    std::size_t fixed_executable_count = 0u;
    /** Closed main-query programs; numeric request visibility never changes this inventory. */
    std::size_t sparse_query_program_count = 1u;
    /** Required family provenance is checked against each GPU's declared policy. */
    MTPVerifierGraphFamily verifier_graph_family = MTPVerifierGraphFamily::BoundedBuckets;
    /** Frozen complete generation boundary and actual parent ownership. */
    std::optional<DeviceGenerationExecutionDomain> generation_domain;
    MTPGenerationParentRole generation_parent_role = MTPGenerationParentRole::Controller;
    /** Canonical MTP helper/controller cache geometry and graph owners. */
    MTPGraphOwnerPlan mtp_graph_owners{MTPRuntimeConfig{}, MTPVerifierGraphFamily::BoundedBuckets, MTPGenerationParentRole::Controller};
    /** Present only when the complete ordinary request program is retained. */
    std::optional<OrdinaryGenerationGraphPlan> ordinary_generation;

    /** @brief Original singleton CUDA layer roster naming the resident mutable-work family. */
    struct ResidentDeepSeekCUDA
    {
        std::size_t layers; ///< Complete admitted main model, not carried MTP layers.
        std::size_t selected_layers; ///< CSA subset with its independently sized shortlist.
    };
    std::optional<ResidentDeepSeekCUDA> resident_deepseek_cuda;

    /** @return true when this declaration names at least one executable. */
    [[nodiscard]] bool enabled() const noexcept
    {
        return !prefill_bucket_rows.empty() ||
               fixed_executable_count != 0u ||
               ordinary_generation.has_value() ||
               mtp_graph_owners.auxiliaryExecutableSlotCount() != 0u;
    }
};

/**
 * @brief Resolve the exact ordinary serving-graph inventory retained at setup.
 * @param prefill_bucket_rows Configured captured-prefill bucket boundaries.
 * @param mtp Runtime execution and retained-capacity policy.
 * @param family Required execution-owned verifier identities, shared with capture.
 * @param parent_role Controller or pipeline follower owning the complete transactions.
 * @param generation_domain Frozen boundary used by per-device ordinary auxiliary projection.
 * @param query_programs Whole-main-model retained query execution programs.
 * @return Inventory consumed by @ref MemoryPlanner before graph construction.
 * @throws std::invalid_argument For an unknown execution domain, retained family, parent role or query count.
 * @throws std::overflow_error When retained model or auxiliary owner counts are not representable.
 *
 * The first request in a reusable model context may execute with MTP disabled
 * while reserving a wider graph family for later requests. Admission must
 * therefore follow retained capacity, not the current execution depth. CUDA
 * conditional branches and HIP ticket-selected transactions consume the same
 * typed cache-owner plan as runtime materialization. Semantic parent fragments
 * are intentionally absent because they do not own independent executables.
 */
[[nodiscard]] inline CapturedServingGraphMemoryInventory
resolveCapturedServingGraphMemoryInventory(
    std::vector<int> prefill_bucket_rows,
    const MTPRuntimeConfig &mtp,
    MTPVerifierGraphFamily family,
    MTPGenerationParentRole parent_role,
    DeviceGenerationExecutionDomain generation_domain,
    std::size_t query_programs = 1u)
{
    if (generation_domain != DeviceGenerationExecutionDomain::NativeDomain &&
        generation_domain != DeviceGenerationExecutionDomain::HostedBoundary)
        throw std::invalid_argument("Serving graph inventory has an unknown generation domain");
    if (query_programs == 0 || query_programs > kSparseQueryExecutionProgramCount)
        throw std::invalid_argument("Serving graph inventory has an unknown query-program family");
    const bool retains_mtp = retainsMTPGraphCapacity(mtp);
    const auto fixed = 1u + (retains_mtp ? 1u : 0u) +
        resolveMTPRetainedServingForwardModelGraphIdentityCount(mtp, family);
    if (fixed > std::numeric_limits<std::size_t>::max() / query_programs)
        throw std::overflow_error("Serving sparse-query native-owner inventory overflows");
    return CapturedServingGraphMemoryInventory{
        .prefill_bucket_rows = std::move(prefill_bucket_rows),
        .fixed_executable_count =
            query_programs * fixed,
        .sparse_query_program_count = query_programs,
        .verifier_graph_family = family,
        .generation_domain = generation_domain,
        .generation_parent_role = parent_role,
        .mtp_graph_owners = MTPGraphOwnerPlan(mtp, family, parent_role, query_programs),
        .ordinary_generation = OrdinaryGenerationGraphPlan{},
    };
}

/// Configuration for a single device in a memory plan.
class NativeContextPreparation;

/** @brief Unpriced packed CPU KV intent. Only the complete allocator BOM sets its budget. */
struct PackedCPUServingRequest
{
    PagedKVTierLimits tiers;       ///< Resolved pool cap and disk route; not an allocation.
    ServingGeometry geometry; ///< Physical page and prefill chunk sizes.
    /**
     * Verifier rows per request (fed token plus the admitted maximum draft
     * depth) when MTP runs on the pool; zero without MTP. Positive values add
     * the shifted page class and the request-owned MTP state bank.
     */
    int mtp_verifier_rows = 0;
    /** What the pools of all ranks of this server can have, once each rank has planned its own. */
    std::optional<ServingPoolShape> agreed;
};

struct DevicePlanConfig
{
    /** Select packed instead of ring accounting; the result belongs to MemoryPlan. */
    std::optional<PackedCPUServingRequest> packed_cpu_serving_request;
    /** Serve on one GPU from a paged pool. The runner itself keeps a batch of one; the seats are in the request. */
    std::optional<GPUServingRequest> gpu_serving_request;

    /** Pure original source index; never a physical capacity, quota or live weight authority. */
    std::shared_ptr<const PlanningTensorIndex> source_tensor_index;
    /** One original CPU paired source, activation and serial workspace declaration. */
    std::shared_ptr<const deepseek4::DSparkCPUColdExecutionRequirements> dspark_cpu;
    /** One original CUDA paired source, activation and serial workspace declaration. */
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkCUDAColdRequirements> dspark_cuda;
    /** Immutable event-program certificate source; production selects installed rows lazily.
     * Recorded bounds can only originate from the named closed replay fixture.
     * This is a BOM input, never a mutable catalog, allocation balance or mode flag.
     */
    NativeOrderingEventBudgetProjection native_ordering_events=NativeOrderingEventBudgetProjection::installed();

    /** Original source/PMA-bound immutable mandatory input; never a copied allocation balance. */
    std::shared_ptr<NativeContextPreparation> native_context_preparation;

    /** MPI rank owning this allocator; -1 is valid for unbound pure estimates. */
    int world_rank = -1;
    DeviceId device;
    size_t device_total_bytes = 0;
    size_t device_free_bytes = 0;
    /** Discovered backing; RankHostPool pools this GPU with its rank's CPU allocator. */
    PhysicalMemoryBacking device_memory_backing = PhysicalMemoryBacking::Dedicated;
    /** RankHostPool only: uncapped physical pool observation (see PhysicalMemoryResource). */
    size_t device_pool_available_bytes = 0;

    /**
     * @return The complete observed allocator for @ref device. Every logical
     *         plan line on this allocator uses this one value, so integrated
     *         GPU backing and its pool observation cannot be dropped by one
     *         contributor and make the physical merge disagree.
     */
    [[nodiscard]] PhysicalMemoryResource deviceResource() const noexcept
    {
        return {.world_rank = world_rank,
                .device = device,
                .total_bytes = device_total_bytes,
                .admission_available_bytes = device_free_bytes,
                .backing = device_memory_backing,
                .pool_available_bytes = device_pool_available_bytes};
    }

    /**
     * @brief Adopt one complete observation of @ref device's allocator.
     * @param resource Observation of this config's rank and device.
     * @throws std::invalid_argument When @p resource names another allocator.
     */
    void adoptDeviceResource(const PhysicalMemoryResource &resource)
    {
        if (resource.world_rank != world_rank || resource.device != device)
            throw std::invalid_argument("Device plan cannot adopt another allocator's observation");
        device_total_bytes = resource.total_bytes;
        device_free_bytes = resource.admission_available_bytes;
        device_memory_backing = resource.backing;
        device_pool_available_bytes = resource.pool_available_bytes;
    }

    /**
     * Host allocator that owns CPU-side state created by this execution graph.
     * A GPU prefix cache, for example, retains a bounded RAM tier in addition
     * to its VRAM staging/device tier. CPU graphs leave this empty because
     * their primary @ref device already names the same physical authority.
     */
    std::optional<PhysicalMemoryResource> associated_host_memory;
        /** @brief Exact rank-local serving pool demand (BOM input).
         *  Set by buildRankMemoryPlanInputs on EXACTLY ONE config per rank (the
         *  designated host owner) when serving is selected; the consumer adds
         *  the PhysicalMemoryOwner::ServingResponsePool owner line once for
         *  this rank. Absent = no serving pool admission. */
        std::optional<std::uint64_t> serving_pool_demand_bytes;

    /** Requested execution policy on compiled PLE consumers. Absence is valid only for
     * lower-level incremental estimates, never a production final table request. */
    std::optional<ImmutableRowTablePolicy> ngram_execution_policy;
    ImmutableLookupSchedule ngram_lookup_schedule=ImmutableLookupSchedule::ConsumerScheduled; ///< Same source-selected lookup phase policy.
    ImmutableRowTableHostPlacement ngram_host_placement = ImmutableRowTableHostPlacement::taskPolicy(); ///< Compiled before quotas, not inferred from CPU ordinal.
    /** Sealed final tier shared across actual PLE participants. Absent in the
     * higher-priority base, which already includes mandatory lookup execution. */
    std::shared_ptr<const ResolvedImmutableRowTablePlacement> ngram_table_placement;
        /** Rank-local immutable pre-quota declarations only; never a live owner or wire pointer. */
        std::shared_ptr<const RetainedHostServiceDeclarations> retained_host_services;
    /** Existing live table lease attested by ModelContext against the same PMA.
     * This is an admission observation, never a parallel allocation ledger. */
    std::size_t retained_immutable_table_bytes = 0u;
    std::size_t retained_immutable_source_table_bytes = 0u; ///< Actual mixed CPU source/cache lease; independent of GPU optional capacity.
    std::size_t retained_immutable_source_lookup_staging_bytes = 0u; ///< Actual subordinate source/grants+mapped channel leases.
    /** Rank-wide actual CPU LocalReady page leases, distinct from the shared source.
     * Only the authored shared coordinator imports this sum; other configs keep zero.
     * GPU local frame/native leases belong to retained_immutable_lookup_staging_bytes. */
    std::size_t retained_immutable_local_ready_staging_bytes = 0u;
    std::size_t retained_immutable_lookup_staging_bytes = 0u; ///< Actual provider request-scratch lease, excluding runner channels.

    /**
     * @brief Exact transient allocations for the original CPU source or GPU upload owner.
     *
     * The device and pinned-host rings are separate physical owners even
     * though they share one upload geometry. CPU source transactions use host bytes only and their typed
     * native input/scratch declaration below. Certified retained preparation
     * leaves both values at zero. A non-zero GPU host value requires
     * @ref associated_host_memory so it can be charged to the rank-local CPU
     * allocator rather than hidden in the GPU subtotal.
     */
    struct WeightLoadStaging
    {
        std::size_t device_bytes = 0u;
        std::size_t host_bytes = 0u;

        /** @return Whether either physical side owns a transient allocation. */
        [[nodiscard]] bool enabled() const noexcept
        {
            return device_bytes != 0u || host_bytes != 0u;
        }
    } weight_load_staging;
    /** Fresh common CPU native-input/consumer scratch root, independent of graph workspace. */
    std::optional<NativeWeightLoadStagingGeometry> native_weight_load_staging;
    /** Original CPU final/source allocation policy; standalone metadata plans use explicit native heap semantics. */
    CPUStoragePlacement native_source_placement = CPUStoragePlacement::local();
    /** Exact original loader tuple that authored the staging bytes above.
     * Absent for retained preparation and CPU sources; never derived from table extent. */
    std::optional<GPUWeightLoadMemoryGeometry> ordinary_weight_load_geometry;

    /**
     * CUDA SMs, ROCm CUs, or configured physical-core CPU workers used by the
     * exact runtime launch/workspace policy.
     */
    int device_compute_units = 0;
    std::optional<ObservedCUDAArchitecture> observed_cuda; ///< Original CUDA member, not the planning process's ordinal.
    CPUExecutionGeometry cpu_execution; ///< Rank-published CPU kernel geometry; absent for GPU resources.
    /**
     * Local backend context is live, so workspace admission may query its
     * exact device-selected kernel policy. Remote and metadata-only plans keep
     * this false and use device-free bounds.
     */
    bool runtime_device_policy_available = false;

    /// Resolved setup pair authored once by the actual attention device-input builder.
    qwen4exp::QwenSparseAttentionArithmetic attention_arithmetic =
        qwen4exp::QwenSparseAttentionArithmetic::FixedFP32; ///< Same admitted arithmetic consumed
                                                            ///< by execution.
    qwen4exp::QwenSparseAttentionPhaseSchedule attention_phase_schedule = qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform;

    MoEGateUpPublicationPolicy gate_up_publication=MoEGateUpPublicationPolicy::Staged; ///< Admitted ordinary M1 counter geometry.
    MoEDownPublicationPolicy down_publication=MoEDownPublicationPolicy::Staged; ///< Admitted ordinary M1 route-fold geometry.

    /// Setup-frozen arithmetic that changes named HC-up activation scratch only.
    QuantizedActivationOperandPrecision qfn_hc_up_activation = kDefaultQwen4ExpHCUpActivation;
    /// Frozen QFN GDN-output activation arithmetic; independent of HC and alpha/beta.
    QuantizedActivationOperandPrecision qfn_gdn_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
    /// Frozen main-only QFN FA-output correction; predictor, HC and GDN remain independent.
    QuantizedActivationOperandPrecision qfn_fa_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
    /// Frozen original-main GDN QKV correction; independent of Z, alpha/beta and output projection.
    QuantizedActivationOperandPrecision qfn_gdn_qkv_activation = QuantizedActivationOperandPrecision::SingleQ8;

    // TP configuration for this device
    int shard_index = 0;
    int total_shards = 1;
    /** Actual rank-declared topology provenance; None cannot authorize fixed-head serving. */
    ImmutableRowTableTPTopology ngram_tp_topology = ImmutableRowTableTPTopology::None;
    /** Checked original pipeline fixed source, including storage-only model devices. */
    std::shared_ptr<const ImmutableFixedHeadPipelineProjection> ngram_fixed_head_pipeline;

    /** Frozen physical expert layout, shared by the activation BOM and graph schema. */
    RoutedExpertComputePolicy routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
    LocalGPUExpertKernelPolicy local_gpu_expert_kernel_policy = LocalGPUExpertKernelPolicy::Generic;
    GPUExpertIntermediateTiling gpu_expert_intermediate_tiling = GPUExpertIntermediateTiling::Coarse128;

    /** @return Whether this arena belongs to the qualified QFN MI50 TP4 domain. */
    bool usesQFNMI50TP4() const noexcept
    { return local_gpu_expert_kernel_policy == LocalGPUExpertKernelPolicy::QFNMI50TP4; }

    /** @return Whether this arena belongs to any qualified gfx906 MI50 continuation cohort. */
    bool usesGFX906MI50Kernels() const noexcept
    { return llaminar2::usesGFX906MI50Kernels(local_gpu_expert_kernel_policy); }


    /// Immutable original per-edge routes; their canonical quote is the only projection transport BOM.
    std::shared_ptr<const DeviceCountedAllGatherTopology> projection_exchange_topology;
    /** Original inventory observation for explicitly declared mapped pooled transport. */
    std::optional<PeerAccessCoverage> ngram_gpu_peer_access;
    /** Original coordinator-to-compute-reader observations, independent of storage edges. */
    std::vector<ImmutableRowTableReaderPeerAccess> ngram_reader_peer_access;

    /**
     * Optional resolved rank-local collective backend for this participant.
     *
     * Absence means this rank installs no LocalTP context. Distributed TP may
     * still shard weights across ranks, so total_shards cannot establish this
     * allocation's presence. A present value must name the concrete backend
     * installed by LocalTP; AUTO is invalid, not an alias for absence.
     */
    std::optional<CollectiveBackendType> local_tp_backend;
    std::optional<RankOrderedNativeResources> rank_ordered_resources; ///< Original communicator quote for this physical participant.
    std::size_t native_collective_bytes = 0; ///< Memory of the native collective library on this card; charged once per card, not per graph owner.

    /** Exact PP parent ownership, independent of transport leadership and TP sharding. */
    PipelineForwardOnlyGraphOwner pipeline_forward_only_graph_owner = PipelineForwardOnlyGraphOwner::None;

    /** Native local PP lifecycle resources, independent of TP weight sharding. */
    std::optional<CollectiveBackendType> local_pipeline_backend;

    /** Adjacent heterogeneous/cross-rank edges owned by this domain leader, never by TP nonleaders. */
    std::vector<CapturedPipelineBoundary> captured_pipeline_boundaries;
    /** Actual receiving TP member's original live-prefix fanout bank, independent of channel leadership. */
    bool pipeline_native_activation_fanout = false;
    bool native_pipeline_maintenance_budget = false; ///< Original all-stage MTP cadence demand; separate derived scalar storage only.
    int hosted_pipeline_activation_rows = 0; ///< Exact admitted row capacity of the sole original-rank hosted bank; zero declares no bank.
    std::size_t native_pipeline_byte_endpoints = 0; ///< Actual incident completed-byte frames on this GPU; no payload storage.

    /**
     * Exact tensor-parallel slice installed by the production assignment authority.
     *
     * Rank-local TP may use uneven query/FFN/vocabulary ranges and may
     * replicate GQA KV heads. `shard_index / total_shards` therefore cannot
     * reconstruct the participant geometry. Cross-rank uniform TP may leave
     * this empty because its validator proves exact divisibility.
     */
    std::optional<DeviceShardingAssignment> tensor_parallel_assignment;

    /**
     * @brief Bind the exact production tensor-parallel assignment.
     * @param assignment Assignment produced by @ref TensorParallelConfig.
     * @throws std::invalid_argument when it names another device/rank or an
     *         invalid local slice.
     */
    void bindTensorParallelAssignment(
        const DeviceShardingAssignment &assignment)
    {
        if (total_shards <= 1 || assignment.local_rank != shard_index ||
            assignment.device != device || !assignment.isValid() ||
            assignment.kv_head_count <= 0 ||
            assignment.d_ff_count <= 0 ||
            assignment.vocab_count <= 0)
        {
            throw std::invalid_argument(
                "Device memory plan tensor-parallel assignment does not match its physical shard identity");
        }
        tensor_parallel_assignment = assignment;
        local_kv_heads = assignment.kv_head_count;
    }

    // PP configuration: layer range
    int first_layer = 0;
    int last_layer = -1;  // -1 = all
    /** Whether this participant owns the graph-captured token embedding. */
    bool owns_embedding = true;

    // KV cache configuration
    std::string kv_precision = "fp16";
    int local_kv_heads = 0;   // After TP sharding, 0 = use profile.n_kv_heads

    /**
     * Prefix-state archive policy retained by this continuation device.
     *
     * GPU archive staging and the bounded device-hot tier are real concurrent
     * owners beside the live KV cache. Keeping the production policy in the
     * device plan lets auto-capacity and final preflight price the same bytes.
     * Routed-expert-only participants ignore this field because they own no KV
     * or recurrent inference state.
     */
    PrefixCacheRuntimeConfig prefix_cache = []
    {
        PrefixCacheRuntimeConfig disabled;
        disabled.enabled = false;
        return disabled;
    }();
    MoERoutedExpertStoragePolicy moe_expert_storage_policy; ///< Explicit Issue #76 SSD-backed routed-expert storage tier policy.
    /// Explicit mandatory post-plan host admissions (e.g. VisionHostTower) reserved before auto-sizing CPU SSD cache.
    std::size_t post_plan_host_admission_reserve_bytes = 0;

    // Runtime parameters
    int batch_size = 1;
    int max_seq_len = 0;  // 0 = use profile.max_seq_len
    int activation_seq_len = 0;  // 0 = use max_seq_len for activation/workspace
    bool mtp_enabled = false;

    /**
     * Exact physical KV-head ownership of the retained shifted MTP cache.
     * This is resolved from the same sidecar policy used by graph construction;
     * memory admission must not infer it from the main cache's TP slice.
     */
    MTPShiftedKVHeadLayout mtp_shifted_kv_head_layout =
        MTPShiftedKVHeadLayout::PrimaryTensorParallelShard;

    /** Flattened retained target rows; ordinary arena schemas retain their positive placeholder, while workspace propagation supplies zero. */
    int mtp_target_query_rows = 2;

    /** Exact ordinary diagnostic output demand within the selected activation envelope. */
    OrdinaryTerminalProjectionCapacity ordinary_terminal_projection;

    /** Retained random-seed request rows, independent of current MTP enablement. */
    int generation_request_capacity = 1;

    /** Exact participant-local terminal-logit ownership used by MTP. */
    MTPTerminalLogitsLayout mtp_terminal_logits_layout =
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;

    /**
     * @brief Resolve publication from the admitted communicator and graph owner.
     * @param owns_terminal_main_layer Whether this interval owns the main head.
     * @return The explicit native-local gather, or participant-local publication.
     *
     * The physical projection layout never implies the archived output width.
     * Deriving this fact from the same immutable local transport declaration
     * avoids a second policy field that ordinary and overlay BOM builders could
     * leave inconsistent. Ordinary terminal projection owns this publication
     * even when no MTP family is retained; predictor capacity is unrelated.
     * The resolver's historical sidecar_produces_logits field also names the
     * ordinary terminal projection here; it does not authorize a predictor.
     */
    [[nodiscard]] MTPTerminalLogitsCollective terminalLogitsCollective(
        bool owns_terminal_main_layer) const noexcept
    {
        return resolveMTPTerminalLogitsCollective({
            .layout = mtp_terminal_logits_layout,
            .sidecar_produces_logits = owns_terminal_main_layer &&
                execution_role == DeviceExecutionMemoryRole::ContinuationGraph,
            .spans_multiple_global_ranks = false,
            .native_local_gpu_tp = device.is_gpu() && total_shards > 1 &&
                local_tp_backend.has_value() &&
                (*local_tp_backend == CollectiveBackendType::NCCL ||
                 *local_tp_backend == CollectiveBackendType::RCCL),
        });
    }

    /** Exact ownership contract for compact routed-expert activation packets. */
    RoutedExpertCompactBufferLifetime routed_expert_compact_buffer_lifetime =
        RoutedExpertCompactBufferLifetime::PerLayerGraphOwned;

    /** Routed projection arithmetic selected by the original graph decision. */
    deepseek4::CountedRoutedArithmetic deepseek_v4_resolved_routed_prefill_arithmetic =
        deepseek4::CountedRoutedArithmetic::ExactQ8;
    RoutedProjectionWorkspaceOwnership routed_projection_workspace =
        RoutedProjectionWorkspaceOwnership::IncludesGenericProjections;

    /** Native graph family whose opaque driver storage must be admitted. */
    CapturedServingGraphMemoryInventory captured_serving_graphs;
    /** Metadata-only original birth; never present alongside a live source. */
    std::optional<PlanningNativeContextDeclaration> planning_native_context_birth;
    /**
     * Owner-published graph-adapter sizes of the candidate's ranks, projected
     * onto execution ranks. Prices GPUs that carry no birth declaration and
     * no live source in this process; never derived from this binary.
     */
    NativeGraphObjectGeometry native_graph_objects;

    /**
     * Diagnostic checkpoint storage retained beside captured executables.
     * Zero is valid only when graph snapshots are disabled. The caller that
     * selects a snapshot topology declares its reference checkpoint bound.
     * Optional effective-cache diagnostics are then priced here from the same
     * physical layer/head/request geometry as live KV storage, never from the
     * smaller prompt-row geometry of reference checkpoints.
     */
    GraphSnapshotMemoryCapacity graph_snapshot_memory;

    /**
     * @brief Number of local participants with an independently runnable serial packet.
     *
     * Required when @ref routed_expert_compact_buffer_lifetime is
     * @ref RoutedExpertCompactBufferLifetime::SerialFamilyPerParticipant and
     * this device owns at least one routed expert.  It is deliberately a
     * count rather than a device heuristic: several logical participants may
     * share one DeviceId while still requiring non-aliasing concurrent storage.
     */
    int serial_routed_expert_participant_count = 0;

    /**
     * @brief Independently runnable graph owners allocating this workspace.
     *
     * A rank-local GPU continuation gives each device runner its own CPU
     * expert graph and WorkspaceAllocator, even when those graphs address one
     * shared CPU physical resource. Admission must sum their non-aliasing
     * workspace blocks. This count does not multiply weights or route packets.
     */
    std::size_t concurrent_workspace_owners = 1u;

    /**
     * @brief Flattened token-row capacity of one serial compact family.
     *
     * Zero uses @ref activation_seq_len and @ref batch_size. ExpertOverlay
     * supplies its resolved captured-segment envelope here because dense graph
     * and KV capacities may be much larger. A positive value also selects the
     * GPU production power-of-two route-family ladder through the resulting
     * `rows * top_k` maximum. CPU participants instead require their immutable
     * cpu_serial_expert_storage declaration, shared with materialization.
     */
    int serial_routed_expert_compact_rows = 0;

    /// Exact immutable CPU serial declaration; absent on GPU and non-serial modes.
    std::shared_ptr<const CPUSerialExpertStorageAdmission> cpu_serial_expert_storage;


    /** Exact model-weight authority installed on this device. */
    DeviceWeightResidency weight_residency;
    /// Stationary TensorSharded CUDA QFN lowers all routed/GDN/QSA stages into persistent megakernels.
    bool cuda_qfn_persistent_megakernels = false;
    /// TensorSharded ROCm QFN lowers all routed/GDN/QSA stages into persistent megakernels.
    bool rocm_qfn_persistent_megakernels = false;

    /** Alternate physical weight views retained concurrently with the primary set. */
    std::vector<AdditionalPersistentWeightSet> additional_weight_sets;

    /** Allocation status of the exact planned weight authority. */
    PreparedWeightAdmission prepared_weight_admission =
        PreparedWeightAdmission::AllocateCompleteSet;

    /**
     * Primary workspace bytes already retained by the exact prepared-model
     * context. The live free-memory observation excludes these bytes, while a
     * newly planned serial family can republish them without allocation.
     */
    std::size_t retained_workspace_bytes = 0u;

    /** Runtime-state role; auxiliary experts never own dense-model caches. */
    DeviceExecutionMemoryRole execution_role =
        DeviceExecutionMemoryRole::ContinuationGraph;

    /** Physical routed-parent owner copied from the same frozen graph authority as materialization. */
    MTPRoutedExpertWeightAuthority mtp_routed_expert_weight_authority =
        MTPRoutedExpertWeightAuthority::SidecarParticipant;

};

/**
 * @brief Identify real sparse-attention consumers within the admitted PP layer interval.
 * @param profile Authenticated model metadata with original global sparse-layer IDs.
 * @param config Existing participant input, including its final layer range and role.
 * @return False for expert-only and GDN-only continuation stages.
 */
inline bool ownsQwenSparseAttentionProgram(const ModelMemoryProfile &profile,
                                           const DevicePlanConfig &config)
{
    const auto *qfn = qwen4exp::memoryGeometry(profile);
    if (!qfn ||
        config.execution_role != DeviceExecutionMemoryRole::ContinuationGraph)
        return false;
    const int last = config.last_layer < 0 ? profile.mainLayerCount() - 1 : config.last_layer;
    return std::any_of(qfn->sparse_decoder_layers.begin(),
                       qfn->sparse_decoder_layers.end(),
                       [&](auto layer) {
                           return static_cast<int>(layer) >= config.first_layer &&
                                  static_cast<int>(layer) <= last;
                       });
}
/**
 * @brief Resolve the program once while authoring an actual attention participant BOM.
 * @param profile Authenticated source metadata; non-QFN and expert-only inputs do not own QSA.
 * @param config Existing complete device input; no capacity is computed here.
 * @param runtime Value-owned startup snapshot with absence preserved.
 * @throws std::invalid_argument For an unsupported explicit program or malformed geometry.
 */
inline void resolveQwenSparseAttentionDeviceProgram(const ModelMemoryProfile &profile,
                                                    DevicePlanConfig &config,
                                                    const RuntimeConfig &runtime)
{
    if (!ownsQwenSparseAttentionProgram(profile, config))
        return;
    // The device input already holds canonical backend-resolved storage. Reuse
    // its existing strict execution-format conversion; do not reinterpret AUTO.
    const auto operands = KVCacheMemoryEstimator::attentionExecutionFormat(config.kv_precision);
    // Qwen4ExpConfig authenticates the published64-coordinate rotary geometry.
    // Both graph batch and retained request capacity must admit the split program.
    const auto policy = qwen4exp::resolveQwenSparseAttentionSetup(
        runtime.attention_setup_request,
        {config.device.type,
         operands,
         operands,
         std::max(config.batch_size, config.generation_request_capacity),
         profile.head_dim,
         64});
    config.attention_arithmetic = policy.arithmetic;
    config.attention_phase_schedule = policy.schedule;
}
/**
 * @brief Copy the admitted owner's policies into factory setup, without re-resolution.
 * @param profile Original source metadata; other model families need no QSA projection.
 * @param inputs Exact device_inputs retained by the successful admission.
 * @param rank Physical rank receiving the immutable factory view.
 * @return Only existing attention participants; expert-only ranks carry an empty pointer.
 * @throws std::invalid_argument For duplicate/conflicting devices or invalid policies.
 */
inline std::shared_ptr<const std::vector<qwen4exp::QwenSparseAttentionParticipantProgram>>
projectAdmittedQwenSparseAttentionPrograms(const ModelMemoryProfile &profile,
                                           const std::vector<DevicePlanConfig> &inputs,
                                           int rank)
{
    if (!qwen4exp::memoryGeometry(profile))
        return {};
    std::vector<qwen4exp::QwenSparseAttentionParticipantProgram> participants;
    for (const auto &input : inputs)
        if (input.world_rank == rank && ownsQwenSparseAttentionProgram(profile, input))
            participants.emplace_back(
                input.device,
                qwen4exp::QwenSparseAttentionResolvedPolicy{input.attention_arithmetic,
                                                            input.attention_phase_schedule},
                input.first_layer,
                input.last_layer < 0 ? profile.mainLayerCount() - 1 : input.last_layer);
    if (participants.empty())
        return {}; // This rank owns no attention graph; factories reject a foreign lookup.
    return qwen4exp::sealQwenSparseAttentionParticipants(std::move(participants));
}

/**
 * @brief Result of selecting one common resident graph-row capacity.
 *
 * GPU participants in one forward graph family must agree on the largest
 * prefill shape that can be resident at once. The full context remains owned
 * by the KV cache, while ordinary activation rows are bounded by this value.
 * Workspace families may still scale with full context when a captured kernel
 * publishes context-partition summaries. Long prompts are represented by
 * serial replays of captured bucket graphs.
 */
struct ResidentGraphMemoryPlan
{
    int resident_graph_rows = 0;
    MemoryPlan memory_plan;
    /** Exact inputs used for this BOM, including unchanged CPU continuation rows. */
    std::vector<DevicePlanConfig> device_inputs;

    /// @brief True when the selected row capacity and full context both fit.
    bool fits() const { return resident_graph_rows > 0 && memory_plan.fits(); }
};

/** @brief Original canonical loader geometry for one exact PLE GPU consumer. */
struct ImmutableRowTableUploadBinding
{
    PhysicalMemoryAllocatorIdentity consumer;
    GPUWeightLoadMemoryGeometry ordinary;
};

class MemoryPlanner
{
public:
    /** @brief Author immutable rank-local CPU service roles from candidate topology BEFORE any quota sizing.
     * @param profile Original source geometry. @param configs Actual candidate continuation/expert instances.
     * @param rank Original local physical rank. @param routed Original authored routed topology, if any.
     * @param world Original rank namespace required by routed host-boundary classification.
     * @return One shared immutable declaration set; no thread, mapping or PMA reservation exists yet.
     */
    static std::shared_ptr<const RetainedHostServiceDeclarations> declareRetainedHostServices(
        const ModelMemoryProfile&,std::vector<DevicePlanConfig>&,int rank,
        const MoERoutedExpertPlacementPlan* routed,const IMPIContext* world);

    /** @brief Price candidate roles using original discovery-rank receipts and canonical physical inventory. */
    static std::shared_ptr<const RetainedHostServiceDeclarations> declareRetainedHostServices(
        const ModelMemoryProfile&,std::vector<DevicePlanConfig>&,int rank,
        const MoERoutedExpertPlacementPlan*,const ClusterInventory&,const RetainedHostServiceBudgetProjection&);

    /** @brief Retain the exact declarations from successful admitted device inputs. */
    [[nodiscard]] static std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>>
    cpuSerialExpertStorageAdmissions(std::span<const DevicePlanConfig> configs);

    /**
     * @brief Project original source and every actual PLE consumer after topology is fixed.
     * @param profile Original model metadata.
     * @param device_groups Exact retained ownership groups, possibly sharing physical consumers.
     * @param host Canonical selected rank-local CPU allocator, independent of NUMA affinity.
     * @param host_placement Explicit RAM locality; task-policy default makes no exact-node claim.
     * @return Checked source/consumer input with duplicate graph-family identities coalesced.
     * @throws std::invalid_argument For absent geometry or inconsistent physical observations.
     */
    static ImmutableRowTablePlacementInput immutableRowTablePlacementInput(
        const ModelMemoryProfile &profile, std::span<const std::vector<DevicePlanConfig>> device_groups,
        PhysicalMemoryResource host,
        ImmutableRowTableHostPlacement host_placement = ImmutableRowTableHostPlacement::taskPolicy());
    /**
     * @brief Project a rank's source consumers, returning absence for unrelated PP/expert stages.
     * @param profile Exact source metadata, including optional native table geometry.
     * @param device_groups Actual fixed retained ownership groups.
     * @param host Canonical rank-local CPU allocator.
     * @param host_placement Explicit RAM locality; task-policy default makes no exact-node claim.
     * @return Checked input only if this rank actually executes PLE.
     * @throws std::invalid_argument For malformed source/observations on a real consumer.
     */
    static std::optional<ImmutableRowTablePlacementInput> immutableRowTablePlacementInputIfConsumed(
        const ModelMemoryProfile &profile, std::span<const std::vector<DevicePlanConfig>> device_groups,
        PhysicalMemoryResource host,
        ImmutableRowTableHostPlacement host_placement = ImmutableRowTableHostPlacement::taskPolicy());

    /**
     * @brief Extract each actual PLE GPU's already-frozen ordinary-loader tuple.
     * @param profile Exact source metadata identifying the PLE block.
     * @param device_groups Selected immutable per-device ownership inputs.
     * @return Unique source-owned bindings; missing original tuples stay absent.
     * @throws std::invalid_argument For conflicting tuples on the same physical consumer.
     */
    static std::vector<ImmutableRowTableUploadBinding> immutableRowTableUploadBindings(
        const ModelMemoryProfile &profile,std::span<const std::vector<DevicePlanConfig>> device_groups);
    /**
     * @brief Project exact mode costs after higher-priority row and expert decisions are frozen.
     * @param profile Original source metadata.
     * @param requested Original tier policy; explicit VRAM has no hosted-mode contribution.
     * @param device_groups Exact retained continuation instances; expert-only devices own no PLE lane.
     * @param ordinary_upload Original per-consumer canonical loader geometry; a missing GPU binding makes fresh VRAM ineligible.
     * @return Incremental tier-dependent arena/channel/executable/upload BOMs; no table payload yet.
     * @throws std::invalid_argument For incomplete source, host or participant geometry.
     * @throws std::overflow_error For unrepresentable exact capacity arithmetic.
     */
    static ImmutableRowTableModeContributions immutableRowTableModeContributions(
        const ModelMemoryProfile &profile,
        const ImmutableRowTablePolicy &requested,
        std::span<const std::vector<DevicePlanConfig>> device_groups,
        std::span<const ImmutableRowTableUploadBinding> ordinary_upload);
    /**
     * @brief Bind final table admission to the actual consumers' frozen host allocator.
     * @param profile Original model source metadata identifying the PLE block.
     * @param requested Lossless user storage preference.
     * @param device_groups Fixed continuation inputs with existing host resources.
     * @param ordinary_upload Frozen original loader geometry for actual GPU consumers.
     * @param host_placement Compiled rank RAM locality, separate from the frozen host allocator.
     * @return Absence without a PLE consumer, otherwise its complete final request.
     * @throws std::invalid_argument For absent, foreign or conflicting host ownership.
     *
     * CPU affinity is not an allocator ordinal: an unbound process may own the
     * whole host. CPU consumers name their allocator directly; GPU consumers
     * name the same host owner already used for their setup and prefix bytes.
     */
    static std::optional<ImmutableRowTableAdmissionRequest> immutableRowTableAdmissionRequest(
        const ModelMemoryProfile &profile, const ImmutableRowTablePolicy &requested,
        std::span<const std::vector<DevicePlanConfig>> device_groups,
        std::span<const ImmutableRowTableUploadBinding> ordinary_upload,
        ImmutableRowTableHostPlacement host_placement);
    /**
     * @brief Reauthenticate a remote setup provision using this receiver's canonical source metadata.
     * @param profile Existing authenticated model metadata; never reconstructed from wire claims.
     * @param requested Declared rank policy retained in the startup request.
     * @param input Authenticated sender resource/extent/locality observations.
     * @param consumers Exact checked temporal consumer graph geometry from that sender.
     * @param execution Sender-authored execution envelope, independently recomputed here.
     * @param required_base Sender's complete fixed BOM, still checked against the joint frozen base.
     * @return Sealed source-authenticated provision or a fatal malformed-input error.
     * @throws std::invalid_argument For foreign source, invalid geometry or changed execution BOM.
     */
    static std::shared_ptr<const ImmutableRowTableExecutionProvision> restoreImmutableRowTableExecutionProvision(
        const ModelMemoryProfile &profile,const ImmutableRowTablePolicy &requested,
        const ImmutableRowTablePlacementInput &input,std::vector<ImmutableRowTableExecutionConsumer> consumers,
        PhysicalMemoryPlan execution,PhysicalMemoryPlan required_base);



    /**
     * @brief Assemble fixed allocations for one ownership group.
     * @param profile Complete model metadata without loaded tensor payloads.
     * @param device_configs Actual retained device graph owners.
     * @return One typed BOM, with process-shared archive storage charged once.
     */
    static MemoryPlan plan(
        const ModelMemoryProfile& profile,
        const std::vector<DevicePlanConfig>& device_configs
    );

    /**
     * @brief Assemble several groups while retaining shared physical-owner identity.
     * @param profile One complete source model shared by the declared groups.
     * @param device_groups Ordered groups of distinct retained graph owners.
     * @return Matching contribution plans; shared archive scratch belongs to its
     *         first declaring group and is absent from subsequent contributions.
     * @throws std::invalid_argument for an empty group inventory or invalid inputs.
     *
     * The result contains contributions, not independently spendable budgets.
     * The caller must admit their complete aggregate through PMA. RAM tiers and
     * graph-private allocations remain additive even when their archive is
     * shared. No ownership state survives this pure setup transaction.
     */
    static std::vector<MemoryPlan> planGroups(
        const ModelMemoryProfile &profile,
        std::span<const std::vector<DevicePlanConfig>> device_groups);

    /**
     * @brief Select the largest configured graph row bucket that fits.
     *
     * Every GPU config is evaluated with the same candidate so LocalTP and
     * other symmetric graph domains cannot silently construct incompatible
     * resident shapes. A retained MTP verifier family can raise that common
     * capacity above the selected prefill bucket; the returned row count and
     * byte plan always describe the complete prefill-plus-MTP graph family.
     * Ordinary CPU configs retain their requested activation length, while CPU
     * routed-expert participants share the captured ticket geometry. When no
     * candidate fits, the returned plan contains the smallest candidate's
     * diagnostics and `fits()` is false.
     */
    static ResidentGraphMemoryPlan planLargestFittingResidentGraphRows(
        const ModelMemoryProfile& profile,
        const std::vector<DevicePlanConfig>& device_configs,
        const std::vector<int>& candidate_rows
    );
private:
    friend class ImmutableRowTableAdmissionParser;
    friend struct test::MemoryPlannerOrderingReplayAccess;
    /** @brief Same receiver-owned reconstruction with a sealed local source; no caps come from wire. */
    static std::shared_ptr<const ImmutableRowTableExecutionProvision> restoreImmutableRowTableExecutionProvisionWithOrderingProjection(
        const ModelMemoryProfile&,const ImmutableRowTablePolicy&,const ImmutableRowTablePlacementInput&,
        std::vector<ImmutableRowTableExecutionConsumer>,PhysicalMemoryPlan,PhysicalMemoryPlan,
        const NativeOrderingEventBudgetProjection&,const std::shared_ptr<const RetainedHostServiceDeclarations>& = {});
    struct SharedOwnerIdentities;
    /**
     * @brief Emit one group's fixed BOM using transaction-owned shared identities.
     * @param profile Complete source metadata.
     * @param devices This group's retained graph owners.
     * @param shared Identity-only ownership of common process objects.
     * @return Sealed contribution, to be aggregated before admission.
     */
    static MemoryPlan planOwnerGroup(const ModelMemoryProfile &profile,
        const std::vector<DevicePlanConfig> &devices, SharedOwnerIdentities &shared);
    /**
     * @brief Size the RAM and the disk below a GPU serving session, and charge them to the host.
     * @param result Gets or extends the row of the host.
     * @return A pool whose pages have the sections of the GPU.
     */
    static PagedKVInstancePlan planGPUServingLowerTier(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg, const GPUServingGeometry &session,
        KVStorageFormat format, int context, MemoryPlan &result);
};

} // namespace llaminar2
