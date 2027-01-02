/**
 * @file WorkspaceMemoryEstimator.cpp
 * @brief Implements model-aware workspace reservation before device materialization.
 *
 * The estimator and the runtime allocator operate at different lifecycle
 * points but share the same kernel requirement formulas. This keeps GGUF
 * preflight aware of routed-expert, recurrent, and dense graph-family pressure
 * before weights consume the memory that exact graph capture will need.
 * Main selected-index QFN attention is arena-owned, so dense source names cannot
 * reserve an uninstantiated full-context FA2 family. Independently dense MTP
 * attention retains its full-context contract.
 * Main and explicitly sharded/replicated MTP attention contribute their actual participant
 * geometries to one stable-name union, including full-context conversion banks.
 */

#include "planning/PlanningExpertSample.h"
#include <span>
#include "planning/WorkspaceMemoryEstimator.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/WeightShardGeometry.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"
#include "models/deepseek4/DeepSeekV4Weights.h"
#include <unordered_map>
#include "models/deepseek4/DeepSeekV4DSparkCPUWorkspace.h"
#include "models/deepseek4/DeepSeekV4OutputSplitPlan.h"
#include "kernels/deepseek4/DeepSeekV4PrefillPostWorkspace.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"
#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeFlowWorkspace.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrefillDecodedKVWorkspace.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#endif
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "memory/CPUGroupedMoEStorageLayout.h"
#include "execution/moe/MoEExpertProjectionOwnership.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "models/qwen4exp/Qwen4ExpCPUMegakernelWorkspace.h"
#include "models/qwen4exp/Qwen4ExpPredictorProjectionGeometry.h"
#include "models/qwen4exp/Qwen4ExpProjectionWorkspace.h"
#include "models/qwen/LayerGraphIdentity.h"

#include "config/GDNHeadAssignment.h"
#include "loaders/PreparedWeightRepresentationContract.h"
#include "utils/DebugEnv.h"
#include "execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "execution/compute_stages/stages/GDNSpeculativeWorkspaceContract.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "execution/moe/MoEOverlayCPUServiceMeasurement.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/ComputeStageUtils.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/FloatingPointGemmWorkspaceABI.h"
#include "kernels/rocm/gemm/ROCmFloatingPointGemmWorkspaceContract.h"
#include "kernels/common/EmbeddingWorkspaceContract.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/gemm/CPUProjectionWorkspaceContract.h"
#include "kernels/attention/AttentionWorkspaceContract.h"
#include "kernels/cuda/attention/CUDAFlashAttentionWorkspaceEnvelope.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/gemm/CUDAQuantisedGemmWorkspaceContract.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.h"
#endif
#include "kernels/kvcache/KVCacheWorkspaceContract.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include "kernels/rocm/attention/ROCmFlashAttentionLaunchPolicy.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmWorkspaceContract.h"
#ifdef HAVE_ROCM
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.h"
#endif
#include "kernels/rope/RoPEWorkspaceContract.h"
#include "utils/VramBillOfMaterials.h"
#include "collective/VocabularyGatherWorkspaceContract.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <stdexcept>
#include <string_view>

namespace llaminar2
{
WorkspacePlanningPolicy WorkspacePlanningPolicy::current() {
    const auto &policy=debugEnv();
    return {policy.gemm.gdn_projection_arithmetic,policy.gemm.moe_router_arithmetic,
        policy.attention.cuda_fa2_q_warp_groups,policy.attention.cuda_fa2_hd256_pv_warps,policy.attention.cuda_fa2_tile_kv};
}


namespace
{
/** @brief One estimate's source-only schema; resolve only at its original first-use boundary. */
class LazyWorkspaceSharding final
{
public:
    /** @brief Borrow the immutable source architecture for this synchronous estimate. */
    explicit LazyWorkspaceSharding(const ModelMemoryProfile &profile) : profile_(profile) {}
    /** @return The canonical schema shared by this estimate's helpers, constructed at most once. */
    const WeightShardingConfig &get()
    {
        if (!value_) value_ = SchemaFactoryRegistry::getWeightShardingConfig(profile_.architecture);
        return *value_;
    }
private:
    const ModelMemoryProfile &profile_;
    std::optional<WeightShardingConfig> value_;
};

/** @return Original retained role, or canonical classification for an explicit synthetic semantic alias. */
WeightRole workspaceSourceRole(const TensorSizeInfo &tensor,const ModelMemoryProfile &profile,const WorkspaceMemoryGeometry &geometry) {
    if(geometry.source_tensor_index) {
        geometry.source_tensor_index->requireProfile(profile);
        if(const auto role=geometry.source_tensor_index->roleForOriginal(tensor))return *role;
    }
    return inferWeightRole(tensor.name);
}


/**
 * @brief Minimum physical envelope for the non-MoE production graph family.
 *
 * The exact routed-expert and recurrent contributions are added separately.
 * The remaining dense graph family includes terminal projection, attention,
 * quantization, decode K-partition, and library descriptor buffers. The 800
 * MiB floor is the measured upper envelope of those simultaneously published
 * names for current production graphs, rounded to a page-friendly boundary.
 */
constexpr size_t kMinimumGpuGraphFamilyBytes =
    800ULL * 1024ULL * 1024ULL;

size_t projectionOutputRows(
    const ModelMemoryProfile& profile,
    std::string_view name_fragment,
    int first_layer,
    int last_layer)
{
    size_t maximum = 0;
    for (const auto& tensor : profile.tensors)
    {
        if (tensor.layer_index < first_layer ||
            tensor.layer_index > last_layer ||
            tensor.name.find(name_fragment) == std::string::npos ||
            tensor.K == 0)
        {
            continue;
        }
        maximum = std::max(maximum, tensor.elements / tensor.K);
    }
    return maximum;
}

size_t shardColumns(size_t columns, int total_shards)
{
    const size_t shards = static_cast<size_t>(std::max(1, total_shards));
    return (columns + shards - 1) / shards;
}

bool hasHybridRecurrentLayer(
    const ModelMemoryProfile& profile,
    int first_layer,
    int last_layer)
{
    return std::any_of(
        profile.tensors.begin(),
        profile.tensors.end(),
        [&](const TensorSizeInfo& tensor)
        {
            return tensor.layer_index >= first_layer &&
                   tensor.layer_index <= last_layer &&
                   tensor.name.find(".ssm_out.weight") != std::string::npos;
        });
}

/**
 * @brief Count logical GDN layers whose rollback slots coexist in one verifier.
 *
 * One `.ssm_out.weight` marker is sufficient to identify a GDN layer and is
 * already part of the metadata-only tensor inventory.  A set protects the
 * admission result from aliases or additional prepared views of that tensor.
 */
std::size_t hybridRecurrentLayerCount(
    const ModelMemoryProfile& profile,
    int first_layer,
    int last_layer)
{
    std::set<int> layers;
    for (const auto& tensor : profile.tensors)
    {
        if (tensor.layer_index >= first_layer &&
            tensor.layer_index <= last_layer &&
            tensor.name.ends_with(".ssm_out.weight"))
        {
            layers.insert(tensor.layer_index);
        }
    }
    return layers.size();
}

/** @brief Recover checked, already-batched direct token and compact route extents. */
std::pair<int, int> compactRoutedExpertWorkspaceRows(
    const ModelMemoryProfile& profile, const WorkspaceMemoryGeometry& geometry);

/**
 * @brief Whether this participant's router owns the CUDA Q8 gate cache.
 *
 * Mirrors MoERoutingStage: only an FP32 prepared router gate (resolved by the
 * same representation contract the loader applies) binds the cache, and only
 * while the Q8 router is enabled. A profile without router tensors keeps the
 * conservative declaration.
 */
MoEWorkspaceBuffers::CUDARouterGateCache plannedCUDARouterGateCache(
    const ModelMemoryProfile& profile, const WorkspaceMemoryGeometry& geometry)
{
    using Cache = MoEWorkspaceBuffers::CUDARouterGateCache;
    if (!debugEnv().gemm.cuda_moe_router_q8)
        return Cache::None;
    bool any_router = false;
    for (const auto& tensor : profile.tensors)
    {
        if (!tensor.name.ends_with(".ffn_gate_inp.weight"))
            continue;
        any_router = true;
        const auto representation = PreparedWeightRepresentationContract::resolve(
            WeightRole::MoERouter, tensor.quant_type, tensor.name, profile.architecture,
            geometry.planning_policy.gdn_projection_arithmetic, geometry.planning_policy.moe_router_arithmetic);
        const bool fp32_source = tensor.quant_type == "F32" || tensor.quant_type == "FP32";
        if (representation == ModelPreparedWeightRepresentation::FP32 ||
            (representation == ModelPreparedWeightRepresentation::SourceNative && fp32_source))
            return Cache::Q8;
    }
    return any_router ? Cache::None : Cache::Q8;
}

/**
 * @brief Compute the exact MoE requirement contribution for one GPU participant.
 *
 * MoE scratch names coexist with the dense GEMM and recurrent names already
 * represented by the base estimate, so their aligned requirement is additive.
 * The same requirement factories are queried later by MoEExpertComputeStage;
 * using them here prevents metadata and graph construction from drifting.
 * @param profile Complete model routing geometry.
 * @param geometry Direct graph rows and any retained compact expert endpoint.
 * @return Aligned stable-name workspace requirement, without duplicate shared buffers.
 */
/**
 * @return Complete MoE graph-family workspace requirements for one device.
 *
 * Shared by the byte quote and the region-aware DeepSeek-V4 launch-scratch
 * overlay so the MoE gate anchor and the chunk-local planes are priced once.
 */
WorkspaceRequirements exactMoEWorkspaceRequirements(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (profile.expert_count == 0)
        return {};
    if (profile.architecture == "nemochonk")
    {
        // NemoChonk lowers every FFN/MoE layer (main + blk.40 MTP) into persistent
        // cooperative megakernels backed by BufferArena::NEMOCHONK_MEGAKERNEL_SCRATCH,
        // never instantiating legacy MoEWorkspaceBuffers.
        return {};
    }

    if (profile.expert_count < 0 ||
        profile.expert_used_count <= 0 ||
        profile.expert_feed_forward_length <= 0)
    {
        throw std::runtime_error(
            "MoE workspace planning requires positive expert_count, "
            "expert_used_count, and expert_feed_forward_length");
    }

    const auto device = geometry.device;
    const size_t batches = static_cast<size_t>(std::max(1, geometry.batch_size));
    const size_t rows =
        static_cast<size_t>(std::max(1, geometry.resident_graph_rows));
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max()) / batches)
    {
        throw std::runtime_error(
            "MoE workspace row envelope exceeds the supported integer geometry");
    }
    const int total_rows = static_cast<int>(rows * batches);

    WorkspaceRequirements requirements;
    if (device.is_cuda())
    {
#ifdef HAVE_CUDA
        if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next)
        {
            // Stationary TensorSharded CUDA QFN models lower every routed layer
            // (0..main-1 and the 1L MTP sidecar) directly into persistent
            // cooperative megakernels (RetainedCUDAPrefillHCFFN +
            // RetainedCUDAGroupedVerifierHCFFN) with their own exact overlaid
            // scratch banks, never instantiating legacy MoEWorkspaceBuffers::cudaMoE.
            const int shards = std::max(1, geometry.total_shards);
            const int routed_f = static_cast<int>(shardColumns(
                static_cast<size_t>(profile.expert_feed_forward_length), shards));
            const int shared_f = geometry.local_d_ff > 0
                ? geometry.local_d_ff
                : static_cast<int>(shardColumns(
                      static_cast<size_t>(std::max(profile.d_ff, profile.expert_feed_forward_length)), shards));
            const int low_rank = profile.flash_next->residual_gate_rank > 0
                ? static_cast<int>(profile.flash_next->residual_gate_rank)
                : 320;
            const int verifier_rows = std::clamp(
                geometry.mtp_target_query_rows > 0 ? geometry.mtp_target_query_rows : total_rows,
                1, cuda::grouped_verifier::kMaxVerifierRows);
            // Mapped GPU+CPU TieredOverlay prefill megakernels append 256 CTAs x 16 KiB
            // (+ 64 B alignment) of per-CTA dispatch/route overlay scratch to the same
            // `qfn_cuda_megakernel_scratch` bank (`kCUDAPrefillOverlayMaxCtas *
            // kRegion1OverlayCtaScratchStrideBytes + 64u`).
            constexpr std::size_t kCUDAPrefillOverlayTailBytes = 256u * 16384u + 64u;
            const std::size_t prefill_hc_bytes =
                cuda::retained_prefill_hc_ffn::retainedCUDAPrefillHCFFNScratchBytes(
                    total_rows, profile.d_model, low_rank,
                    profile.expert_count, profile.expert_used_count, routed_f, shared_f) +
                kCUDAPrefillOverlayTailBytes;
            const std::size_t verifier_hc_bytes =
                cuda::grouped_verifier_hc_ffn::groupedVerifierHCFFNScratchBytes(
                    verifier_rows, profile.d_model, low_rank,
                    profile.expert_count, profile.expert_used_count, routed_f, shared_f);
            const int local_gdn_k_heads = std::max(1, profile.gdn_group_count / shards);
            const int local_gdn_v_heads = std::max(1, profile.gdn_time_step_rank / shards);
            const int local_qsa_q_heads = geometry.local_query_heads > 0
                ? geometry.local_query_heads
                : std::max(1, profile.n_heads / shards);
            const std::size_t prefill_gdn_bytes =
                cuda::retained_prefill_gdn::retainedCUDAPrefillGDNScratchBytes(
                    total_rows, profile.d_model, low_rank, local_gdn_k_heads, local_gdn_v_heads);
            const std::size_t verifier_gdn_bytes =
                cuda::grouped_verifier_gdn::groupedVerifierGDNScratchBytes(
                    verifier_rows, profile.d_model, low_rank, local_gdn_v_heads);
            const std::size_t prefill_qsa_pre_bytes =
                cuda::retained_prefill_qsa::retainedCUDAPrefillQSAPreScratchBytes(
                    total_rows, profile.d_model, low_rank);
            const std::size_t prefill_qsa_post_bytes =
                cuda::retained_prefill_qsa::retainedCUDAPrefillQSAPostScratchBytes(
                    total_rows, local_qsa_q_heads * std::max(1, profile.head_dim), profile.d_model);
            const std::size_t verifier_qsa_pre_bytes =
                cuda::grouped_verifier_qsa::groupedVerifierQSAPreScratchBytes(
                    verifier_rows, profile.d_model, low_rank);
            const std::size_t verifier_qsa_post_bytes =
                cuda::grouped_verifier_qsa::groupedVerifierQSAPostScratchBytes(
                    verifier_rows, local_qsa_q_heads);
            // All 6 persistent CUDA QFN megakernels execute strictly serially
            // (`SerialGraphFamily`) and share one arena-overlaid transient bank.
            const std::size_t overlaid_megakernel_bytes = std::max({
                prefill_hc_bytes,
                verifier_hc_bytes,
                prefill_gdn_bytes,
                verifier_gdn_bytes,
                prefill_qsa_pre_bytes,
                prefill_qsa_post_bytes,
                verifier_qsa_pre_bytes,
                verifier_qsa_post_bytes,
            });
            requirements.buffers.emplace_back(
                "qfn_cuda_megakernel_scratch", overlaid_megakernel_bytes, 256, true);
            // M1 RetainedCUDAGDN + RetainedCUDAQSAAttention + MappedOverlay ReturnFoldGate
            // retain compact non-overlaid runtime banks (~1.2 MiB when --no-mtp omits the
            // 4 MiB MTP shared-runtime envelope).
            requirements.buffers.emplace_back(
                "qfn_cuda_retained_m1_scratch", 2u * 1024u * 1024u, 256, true);
            return requirements;
        }
#endif
        requirements = MoEWorkspaceBuffers::cudaMoE(
            total_rows,
            profile.d_model,
            profile.expert_feed_forward_length,
            profile.expert_count,
            profile.expert_used_count,
            plannedCUDARouterGateCache(profile, geometry));
    }
    else if (device.is_rocm())
    {
#ifdef HAVE_ROCM
        // Every main routed layer and the 1L MTP predictor layer lower into
        // persistent cooperative megakernels on ROCm QFN and never instantiate
        // legacy MoEWorkspaceBuffers::rocmMoE (~760 MiB).
        if (geometry.rocm_qfn_persistent_megakernels && profile.flash_next)
        {
            // TensorSharded ROCm QFN lowers every routed/GDN/QSA layer directly
            // into persistent cooperative megakernels with an overlaid transient
            // scratch bank, never instantiating legacy MoEWorkspaceBuffers::rocmMoE.
            const int shards = std::max(1, geometry.total_shards);
            const int routed_f = static_cast<int>(shardColumns(
                static_cast<size_t>(profile.expert_feed_forward_length), shards));
            const int shared_f = geometry.local_d_ff > 0
                ? geometry.local_d_ff
                : static_cast<int>(shardColumns(
                      static_cast<size_t>(std::max(profile.d_ff, profile.expert_feed_forward_length)), shards));
            const int low_rank = profile.flash_next->residual_gate_rank > 0
                ? static_cast<int>(profile.flash_next->residual_gate_rank)
                : 320;
            const int verifier_rows = std::clamp(
                geometry.mtp_target_query_rows > 0 ? geometry.mtp_target_query_rows : total_rows,
                1, 16);
            const std::size_t prefill_hc_bytes =
                rocm::retained_prefill_hc_ffn::retainedROCmPrefillHCFFNScratchBytes(
                    total_rows, profile.d_model, low_rank,
                    profile.expert_count, profile.expert_used_count, routed_f, shared_f);
            const std::size_t verifier_hc_bytes =
                rocm::grouped_verifier_hc_ffn::groupedVerifierHCFFNScratchBytes(
                    verifier_rows, profile.d_model, low_rank,
                    profile.expert_count, profile.expert_used_count, routed_f, shared_f);
            const int local_gdn_k_heads = std::max(1, profile.gdn_group_count / shards);
            const int local_gdn_v_heads = std::max(1, profile.gdn_time_step_rank / shards);
            const int local_qsa_q_heads = geometry.local_query_heads > 0
                ? geometry.local_query_heads
                : std::max(1, profile.n_heads / shards);
            const std::size_t prefill_gdn_bytes =
                rocm::retained_prefill_gdn::retainedROCmPrefillGDNScratchBytes(
                    total_rows, profile.d_model, low_rank, local_gdn_k_heads, local_gdn_v_heads);
            const std::size_t verifier_gdn_bytes =
                rocm::grouped_verifier_gdn::groupedVerifierGDNScratchBytes(
                    verifier_rows, profile.d_model, low_rank, local_gdn_v_heads);
            const std::size_t prefill_qsa_pre_bytes =
                rocm::retained_prefill_qsa::retainedROCmPrefillQSAPreScratchBytes(
                    total_rows, profile.d_model, low_rank);
            const std::size_t prefill_qsa_post_bytes =
                rocm::retained_prefill_qsa::retainedROCmPrefillQSAPostScratchBytes(
                    total_rows, profile.d_model, local_qsa_q_heads * std::max(1, profile.head_dim));
            const std::size_t verifier_qsa_pre_bytes =
                rocm::grouped_verifier_qsa::groupedVerifierQSAPreScratchBytes(
                    verifier_rows, profile.d_model, low_rank);
            const std::size_t verifier_qsa_post_bytes =
                rocm::grouped_verifier_qsa::groupedVerifierQSAPostScratchBytes(
                    verifier_rows, local_qsa_q_heads * std::max(1, profile.head_dim));
            // ROCm QFN persistent megakernels register distinct SerialGraphFamily
            // buffer names (qfn_retained_prefill_qsa_pre/post, gdn, hc_ffn, and
            // grouped_verifier_*) rather than aliasing under one name; price each
            // retained family member cleanly so PMA budget matches runtime.
            requirements.buffers.emplace_back(
                "qfn_retained_prefill_hc_ffn", prefill_hc_bytes, 256, true);
            requirements.buffers.emplace_back(
                "qfn_retained_prefill_gdn", prefill_gdn_bytes, 256, true);
            requirements.buffers.emplace_back(
                "qfn_retained_prefill_qsa_pre", prefill_qsa_pre_bytes, 256, true);
            requirements.buffers.emplace_back(
                "qfn_retained_prefill_qsa_post", prefill_qsa_post_bytes, 256, true);
            if (geometry.mtp_target_query_rows > 0)
            {
                requirements.buffers.emplace_back(
                    "qfn_grouped_verifier_hc_ffn", verifier_hc_bytes, 256, true);
                requirements.buffers.emplace_back(
                    "qfn_grouped_verifier_gdn", verifier_gdn_bytes, 256, true);
                requirements.buffers.emplace_back(
                    "qfn_grouped_verifier_qsa_pre", verifier_qsa_pre_bytes, 256, true);
                requirements.buffers.emplace_back(
                    "qfn_grouped_verifier_qsa_post", verifier_qsa_post_bytes, 256, true);
            }
            requirements.buffers.emplace_back(
                "qfn_rocm_retained_m1_scratch", 1024u * 1024u, 256, true);
            return requirements;
        }
#endif
        requirements = MoEWorkspaceBuffers::rocmMoE(
            total_rows,
            profile.d_model,
            profile.expert_feed_forward_length,
            profile.expert_count,
            profile.expert_used_count, geometry.gate_up_publication, geometry.down_publication);
    }
    else
    {
        throw std::runtime_error(
            "MoE workspace planning received a non-GPU device after GPU sizing began");
    }
    if (geometry.compact_routed_expert_token_rows)
    {
        // Continuations that own experts also retain the compact endpoint.
        // Each routed row is a single expert invocation, so top-k becomes one
        // while the row count includes the original top-k. Merge stable names
        // once, exactly as the serial graph-family workspace allocator does.
        const auto compact_rows = compactRoutedExpertWorkspaceRows(profile, geometry).second;
        requirements.merge(device.is_cuda()
            ? MoEWorkspaceBuffers::cudaMoE(compact_rows, profile.d_model,
                profile.expert_feed_forward_length, profile.expert_count, 1,
                plannedCUDARouterGateCache(profile, geometry))
            : MoEWorkspaceBuffers::rocmMoE(compact_rows, profile.d_model,
                profile.expert_feed_forward_length, profile.expert_count, 1, geometry.gate_up_publication, geometry.down_publication));
    }
    return requirements;
}

/** @brief Add two byte counts while rejecting an unrepresentable plan. */
size_t checkedAdd(size_t left, size_t right, std::string_view contribution)
{
    if (right > std::numeric_limits<size_t>::max() - left)
    {
        throw std::runtime_error(
            "Workspace byte overflow while adding " +
            std::string(contribution));
    }
    return left + right;
}

/** @brief Multiply workspace cardinalities without permitting wraparound. */
size_t checkedMultiply(size_t left, size_t right, std::string_view contribution)
{
    if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    {
        throw std::runtime_error(
            "Workspace byte overflow while multiplying " +
            std::string(contribution));
    }
    return left * right;
}

/** @brief Apply the allocator's 256-byte persistent-buffer alignment. */
size_t alignedWorkspaceBytes(size_t bytes)
{
    constexpr size_t alignment = 256;
    if (bytes > std::numeric_limits<size_t>::max() - (alignment - 1))
    {
        throw std::runtime_error(
            "Workspace byte overflow while applying buffer alignment");
    }
    return (bytes + alignment - 1) & ~(alignment - 1);
}

/**
 * @brief Price every persistent GDN rollback buffer in a grouped verifier.
 *
 * Transient main/verifier workspaces are event-ordered and can share the
 * serial-family allocation.  State snapshots cannot: each logical GDN layer
 * retains one independently addressable row bank until verification commits.
 * The stage-level byte arithmetic comes from GDNSpeculativeWorkspaceContract;
 * this function only applies TP geometry, layer multiplicity, and per-buffer
 * alignment.
 */
size_t exactHybridVerifierStateWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (geometry.mtp_target_query_rows <= 0)
        return 0;

    const std::size_t layer_count = hybridRecurrentLayerCount(
        profile, geometry.first_layer, geometry.last_layer);
    if (layer_count == 0u)
    {
        if (geometry.gpu_gdn_retention)
            throw std::invalid_argument("Explicit retained GDN workspace requires an owned recurrent layer");
        return 0;
    }
    if (profile.gdn_state_size <= 0 ||
        profile.gdn_group_count <= 0 ||
        profile.gdn_time_step_rank <= 0 ||
        profile.gdn_conv_kernel_size <= 1 ||
        profile.n_heads <= 0 || geometry.total_shards <= 0)
    {
        throw std::runtime_error(
            "Hybrid MTP workspace admission requires complete GDN metadata");
    }

    const int local_query_heads =
        geometry.local_query_heads > 0
            ? geometry.local_query_heads
            : profile.n_heads / geometry.total_shards;
    const int local_query_head_start =
        geometry.total_shards > 1
            ? geometry.local_query_head_start
            : 0;
    const auto assignment = GDNHeadAssignment::fromPartition(
        profile.gdn_group_count,
        profile.gdn_time_step_rank,
        local_query_head_start,
        local_query_heads,
        profile.n_heads);

    const std::size_t expected_inner = checkedMultiply(
        static_cast<std::size_t>(profile.gdn_time_step_rank),
        static_cast<std::size_t>(profile.gdn_state_size),
        "global GDN value geometry");
    if (profile.gdn_inner_size > 0 &&
        static_cast<std::size_t>(profile.gdn_inner_size) != expected_inner)
    {
        throw std::runtime_error(
            "Hybrid MTP workspace cannot represent GDN inner_size as value heads times state_size");
    }

    const std::size_t local_channels = assignment.localFusedRows(
        profile.gdn_state_size);
    if (local_channels >
        static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::runtime_error(
            "Participant-local GDN fused width exceeds int");
    }
    // CPU keeps its current host batch contract. GPU request capacity comes
    // from the generation owner, never generic prefill batching or a ceiling.
    const int request_capacity = geometry.device.is_gpu()
        ? gdn_workspace::gpuVerifierRequestRows(geometry.mtp_target_query_rows,
              geometry.generation_request_capacity).requests()
        : std::max(1, geometry.batch_size);
#ifdef HAVE_CUDA
    if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next &&
        geometry.mtp_target_query_rows <= cuda::grouped_verifier::kMaxVerifierRows)
    {
        if (geometry.gpu_gdn_retention)
        {
            const auto &contract = *geometry.gpu_gdn_retention;
            const auto &native = contract.geometry();
            if (contract.physicalRows() != geometry.mtp_target_query_rows ||
                native.requests() != request_capacity ||
                native.heads() != assignment.localValueHeads() ||
                native.keyWidth() != profile.gdn_state_size || native.valueWidth() != profile.gdn_state_size)
                throw std::invalid_argument("Explicit retained GDN geometry differs from admitted verifier ownership");
        }
        // RetainedCUDAGroupedVerifierGDNStage records compact per-row recurrence
        // deltas (k_norm, v_delta, beta) and short-conv snapshots rather than
        // full dense [M, H, D, D] recurrence state matrices.
        const std::size_t conv_state_floats = checkedMultiply(
            local_channels,
            static_cast<std::size_t>(profile.gdn_conv_kernel_size - 1),
            "QFN CUDA verifier short-conv state");
        const std::size_t conv_bytes = checkedMultiply(
            checkedMultiply(static_cast<std::size_t>(geometry.mtp_target_query_rows),
                conv_state_floats, "QFN CUDA verifier short-conv rows"),
            sizeof(float), "QFN CUDA verifier short-conv bytes");
        const std::size_t rec_bytes =
            cuda::grouped_verifier_gdn::groupedVerifierGDNCompactRecurrenceBytes(
                geometry.mtp_target_query_rows, assignment.localValueHeads());
        const std::size_t per_layer = checkedAdd(
            alignedWorkspaceBytes(conv_bytes),
            alignedWorkspaceBytes(rec_bytes),
            "QFN CUDA verifier compact per-layer snapshots");
        return checkedMultiply(layer_count, per_layer, "QFN CUDA verifier compact GDN snapshots");
    }
#endif
    const auto recurrence = [&] {
        if (geometry.gpu_gdn_retention)
        {
            const auto &contract = *geometry.gpu_gdn_retention;
            const auto &native = contract.geometry();
            if (contract.physicalRows() != geometry.mtp_target_query_rows ||
                native.requests() != request_capacity ||
                native.heads() != assignment.localValueHeads() ||
                native.keyWidth() != profile.gdn_state_size || native.valueWidth() != profile.gdn_state_size)
                throw std::invalid_argument("Explicit retained GDN geometry differs from admitted verifier ownership");
            return gdn_workspace::recurrenceStateFootprint(contract);
        }
        return gdn_workspace::recurrenceStateFootprint(
            geometry.mtp_target_query_rows, request_capacity, assignment.localValueHeads(),
            profile.gdn_state_size, profile.gdn_state_size,
            geometry.device.is_cpu() ? GDNStateStorage::CPUFixedEpoch : GDNStateStorage::DeviceDense);
    }();
    const auto short_conv = gdn_workspace::shortConvStateFootprint(
        geometry.mtp_target_query_rows, request_capacity,
        static_cast<int>(local_channels), profile.gdn_conv_kernel_size);

    const std::size_t per_layer_slots = checkedAdd(
        alignedWorkspaceBytes(recurrence.slot_bytes),
        alignedWorkspaceBytes(short_conv.slot_bytes),
        "per-layer GDN verifier slots");
    size_t bytes = checkedMultiply(
        layer_count,
        per_layer_slots,
        "GDN layer count and verifier slots");
    // CPU recurrence builds retained checkpoints/logs directly, so both CPU
    // recurrence and short-convolution need only their per-layer slot payloads.
    // GPU kernels retain one role-shared mutable bank for each state family.
    if (geometry.device.is_gpu())
    {
        bytes=checkedAdd(bytes,alignedWorkspaceBytes(recurrence.work_bytes),
            "shared GDN recurrence verifier work");
        bytes=checkedAdd(bytes,alignedWorkspaceBytes(short_conv.work_bytes),
            "shared GDN short-convolution verifier work");
    }
    return bytes;
}

/** @brief Whether a source tensor selects the floating GEMM implementation. */
bool isFloatingWeight(const TensorSizeInfo& tensor)
{
    return tensor.quant_type == "F32" || tensor.quant_type == "F16" ||
           tensor.quant_type == "FP16" || tensor.quant_type == "BF16";
}

/** @brief Whether a GGUF parent tensor stacks every routed expert. */
bool isRoutedExpertWeight(std::string_view name)
{
    return name.ends_with(".ffn_gate_exps.weight") ||
           name.ends_with(".ffn_up_exps.weight") ||
           name.ends_with(".ffn_down_exps.weight");
}

/** @brief Whether a tensor is prepared through the quantized NativeQuantised GEMM. */
bool isQuantizedMatrixWeight(const TensorSizeInfo& tensor)
{
    // Integer tables (e.g. DeepSeek-V4 INT32 hash routing) are lookups, not projections.
    return tensor.K > 0u && tensor.elements >= tensor.K &&
           tensor.elements % tensor.K == 0u &&
           !tensor.quant_type.empty() && !isFloatingWeight(tensor) &&
           tensor.quant_type != "I32" && tensor.quant_type != "INT32";
}

/** @brief Whether a matrix supplies the terminal vocabulary projection. */
bool isTerminalProjectionWeight(std::string_view name)
{
    return name == "output.weight" ||
           name.find("lm_head") != std::string_view::npos;
}

/** @brief One exact interval on a schema-owned logical TP dimension. */
struct WorkspaceLogicalInterval
{
    std::size_t start = 0u;
    std::size_t count = 0u;
    std::size_t total = 0u;
};

/** @brief One participant-local GEMM matrix shape. */
struct WorkspaceMatrixShape
{
    int output_columns = 0;
    int input_columns = 0;

    [[nodiscard]] bool valid() const noexcept
    {
        return output_columns > 0 && input_columns > 0;
    }
};

/** @brief Narrow a checked workspace cardinality to the kernel's integer ABI. */
int checkedWorkspaceDimension(std::size_t value, std::string_view name)
{
    if (value == 0u ||
        value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        throw std::runtime_error(
            "Workspace matrix " + std::string(name) +
            " is outside the positive int range");
    }
    return static_cast<int>(value);
}

/** @brief Divide one semantic TP dimension with remainder ownership. */
WorkspaceLogicalInterval equalWorkspaceInterval(
    int total,
    const WorkspaceMemoryGeometry& geometry,
    std::string_view name)
{
    if (total <= 0 || geometry.total_shards <= 0 ||
        geometry.shard_index < 0 ||
        geometry.shard_index >= geometry.total_shards)
    {
        throw std::runtime_error(
            "Workspace cannot divide invalid " + std::string(name) +
            " TP geometry");
    }
    const std::size_t extent = static_cast<std::size_t>(total);
    const std::size_t degree =
        static_cast<std::size_t>(geometry.total_shards);
    const std::size_t index =
        static_cast<std::size_t>(geometry.shard_index);
    const std::size_t quotient = extent / degree;
    const std::size_t remainder = extent % degree;
    const std::size_t count = quotient + (index < remainder ? 1u : 0u);
    if (count == 0u)
    {
        throw std::runtime_error(
            "Workspace TP degree exceeds " + std::string(name));
    }
    return {
        .start = index * quotient + std::min(index, remainder),
        .count = count,
        .total = extent,
    };
}

/**
 * @brief Resolve the exact local interval for a schema dimension.
 *
 * Explicit rank-planner assignments win. Uniform TP uses the same quotient
 * and remainder rule as weight preparation; it never guesses by flat bytes.
 */
WorkspaceLogicalInterval workspaceLogicalInterval(
    WeightDimensionType dimension,
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,
    std::optional<int> source_ffn = std::nullopt)
{
    int total = 0;
    int start = 0;
    int count = 0;
    switch (dimension)
    {
    case WeightDimensionType::Heads:
    case WeightDimensionType::ProportionalHeads:
    case WeightDimensionType::FusedQKVHeads:
        total = profile.n_heads;
        start = geometry.local_query_head_start;
        count = geometry.local_query_heads;
        break;
    case WeightDimensionType::KVHeads:
        total = profile.n_kv_heads;
        start = geometry.local_kv_head_start;
        count = geometry.local_kv_heads;
        break;
    case WeightDimensionType::FFNHidden:
        total = source_ffn.value_or(profile.d_ff);
        start = geometry.local_d_ff_start;
        count = geometry.local_d_ff;
        break;
    case WeightDimensionType::Vocab:
        total = profile.vocab_size;
        start = geometry.local_vocab_start;
        count = geometry.local_vocab;
        break;
    case WeightDimensionType::Bias1D:
    case WeightDimensionType::None:
        throw std::runtime_error(
            "Sharded workspace matrix lacks a schema-owned dimension");
    }

    if (!geometry.has_exact_tensor_parallel_assignment)
    {
        if (dimension == WeightDimensionType::KVHeads &&
            total > 0 && total < geometry.total_shards)
        {
            return {
                .start = 0u,
                .count = static_cast<std::size_t>(total),
                .total = static_cast<std::size_t>(total),
            };
        }
        return equalWorkspaceInterval(total, geometry, "logical dimension");
    }
    if (total <= 0 || start < 0 || count <= 0 || start > total - count)
    {
        throw std::runtime_error(
            "Workspace received an invalid exact TP assignment");
    }
    return {
        .start = static_cast<std::size_t>(start),
        .count = static_cast<std::size_t>(count),
        .total = static_cast<std::size_t>(total),
    };
}

/** @brief Apply a semantic interval to one physical matrix axis. */
std::size_t workspaceAxisExtent(
    std::size_t complete,
    WorkspaceLogicalInterval interval,
    std::string_view name)
{
    if (complete == 0u || interval.total == 0u ||
        interval.start > interval.total - interval.count)
    {
        throw std::runtime_error(
            "Workspace cannot slice invalid " + std::string(name));
    }
    const std::size_t begin = checkedMultiply(
        complete, interval.start, name) / interval.total;
    const std::size_t end = checkedMultiply(
        complete, interval.start + interval.count, name) / interval.total;
    if (end <= begin)
    {
        throw std::runtime_error(
            "Workspace TP slice is empty for " + std::string(name));
    }
    return end - begin;
}

/** @brief Whether this exact graph scope owns a predictor in addition to main verifier rows. */
bool ownsRetainedPredictor(const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry)
{
    return geometry.mtp_target_query_rows > 0 && profile.mtp_layer_count > 0 &&
        (weightScopeOwnsTerminal(geometry.weight_components) ||
         (geometry.first_layer >= profile.mainLayerCount() &&
          geometry.first_layer < profile.totalLayerCount()));
}

/** @brief Whether a layer belongs to the retained replicated MTP sidecar. */
bool isRetainedMTPSidecarLayer(
    const TensorSizeInfo& tensor,
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    return ownsRetainedPredictor(profile, geometry) && tensor.layer_index >= 0 &&
           tensor.layer_index >= profile.mainLayerCount();
}

/** @brief Resolve exact source-owned row use without pricing dormant/nonexecuted predictor operations. */
int qwenPredictorProjectionRows(const TensorSizeInfo &tensor,const ModelMemoryProfile &profile,
    const WorkspaceMemoryGeometry &geometry,int ordinary_rows,int shifted_prefill_rows)
{
    return Qwen4ExpPredictorProjectionGeometry::workspaceRows(ordinary_rows,shifted_prefill_rows,
        workspaceSourceRole(tensor,profile,geometry),tensor.name,tensor.layer_index,profile.mainLayerCount(),
        profile.flash_next ? std::optional{profile.flash_next->residual_branches} : std::nullopt,
        profile.flash_next_predictor);
}
/** @brief Preserve legacy model pricing while requiring explicit QFN shard/replica policy. */
bool predictorIsReplicated(const ModelMemoryProfile &profile,const WorkspaceMemoryGeometry &geometry)
{
    if (!profile.flash_next) return true;
    if (!profile.flash_next_predictor || !profile.flash_next_predictor->validForMainLayers(profile.mainLayerCount()))
        throw std::invalid_argument("Active QFN predictor workspace requires its exact source/attention/norm policy");
    return Qwen4ExpPredictorProjectionGeometry::requireLayout(geometry.mtp_dense_layout)==
        MTPShiftedKVHeadLayout::FullModelPerParticipant;
}

/** @brief Whether the continuation graph materializes this matrix. */
bool workspaceOwnsTensorImpl(
    const TensorSizeInfo& tensor,
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    const auto role = workspaceSourceRole(tensor,profile,geometry);
    if (role == WeightRole::ImmutableRowTable || isImmutableFP32WeightRole(role) ||
        isDeepSeekV4NativeOperandRole(role)) return false;
    if (tensor.layer_index < 0)
    {
        if ((workspaceSourceRole(tensor,profile,geometry)==WeightRole::Embedding))
        {
            // A terminal-only participant materializes a tied LM-head from the
            // embedding source even though it performs no embedding lookup.
            const bool tied_head = weightScopeOwnsTerminal(geometry.weight_components) &&
                std::none_of(profile.tensors.begin(), profile.tensors.end(),
                    [](const TensorSizeInfo &source) { return isTerminalProjectionWeight(source.name); });
            return weightScopeOwnsEmbedding(geometry.weight_components) || tied_head;
        }
        if (geometry.weight_components == WeightComponentScope::LayersOnly)
            return false;
        if (isTerminalProjectionWeight(tensor.name) || role == WeightRole::OutputNorm)
            return weightScopeOwnsTerminal(geometry.weight_components);
        if (!weightScopeOwnsTerminal(geometry.weight_components))
        {
            // The model schema owns terminal mixer names; HC is not a global norm alias.
            const auto terminal_names = SchemaFactoryRegistry::getFactory(profile.architecture)->terminalInputWeightNames();
            if (std::any_of(terminal_names.begin(), terminal_names.end(),
                    [&](const char *name) { return tensor.name == name; }))
                return false;
        }
    }
    return tensor.layer_index < 0 ||
           (tensor.layer_index >= geometry.first_layer &&
            tensor.layer_index <= geometry.last_layer) ||
           isRetainedMTPSidecarLayer(tensor, profile, geometry);
}

/** @brief Normalize one original routed parent to [N,K] without replacing its full source expert axis. */
WorkspaceMatrixShape routedExpertSourceMatrixShape(const TensorSizeInfo& tensor,const ModelMemoryProfile& profile)
{
    if(tensor.K==0 || tensor.elements<tensor.K || tensor.elements%tensor.K!=0)return {};
    const auto rows=tensor.elements/tensor.K;
    if(profile.expert_count<=0 || rows%static_cast<size_t>(profile.expert_count)!=0)
        throw std::runtime_error("Routed expert workspace cannot recover one matrix from "+tensor.name);
    return {.output_columns=checkedWorkspaceDimension(rows/static_cast<size_t>(profile.expert_count),"expert output columns"),
        .input_columns=checkedWorkspaceDimension(tensor.K,"expert input columns")};
}

/**
 * @brief Resolve the exact local N/K shape used by prepared weight loading.
 *
 * The MTP sidecar's dense block is deliberately replicated per participant.
 * Routed-expert parents are divided by expert identity rather than TP matrix
 * axes, because one prepared expert kernel always sees one complete matrix.
 */
WorkspaceMatrixShape localWorkspaceMatrixShape(
    const TensorSizeInfo& tensor,
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,
    const WeightShardingConfig& sharding,
    bool force_full_terminal)
{
    if(isRoutedExpertWeight(tensor.name))return routedExpertSourceMatrixShape(tensor,profile);
    if (tensor.K == 0u || tensor.elements < tensor.K || tensor.elements % tensor.K != 0u)return {};
    std::size_t output_columns=tensor.elements/tensor.K,input_columns=tensor.K;

    const bool replicated_sidecar = isRetainedMTPSidecarLayer(tensor,profile,geometry) &&
        predictorIsReplicated(profile,geometry);
    if (geometry.total_shards > 1 && !replicated_sidecar &&
        !(force_full_terminal && isTerminalProjectionWeight(tensor.name)))
    {
        const auto [mode, dimension] =
            sharding.getModeAndDimension(tensor.name);
        if (isDeepSeekV4AttentionShardDimension(dimension))
        {
            if (!geometry.has_exact_tensor_parallel_assignment)
                throw std::invalid_argument("DeepSeek-V4 TP workspace requires the original participant assignment");
            // These are the already projected fields of the typed participant,
            // not a new N/K split. The same source rectangle drives the loader
            // and prepared-weight BOM as well as this workspace consumer.
            const DeviceShardingAssignment participant{.device = geometry.device,
                .head_start = geometry.local_query_head_start, .head_count = geometry.local_query_heads,
                .kv_head_start = geometry.local_kv_head_start, .kv_head_count = geometry.local_kv_heads,
                .local_rank = geometry.shard_index};
            const auto local = WeightShardGeometryResolver(profile, geometry.device, geometry.shard_index,
                geometry.total_shards, participant).resolve(tensor);
            if (!local.matrix()) return {}; // Raw sink vector has no projection workspace.
            return {.output_columns = checkedWorkspaceDimension(local.matrix()->rows, "DeepSeek-V4 local N"),
                .input_columns = checkedWorkspaceDimension(local.matrix()->columns, "DeepSeek-V4 local K")};
        }
        if (mode != WeightShardingMode::Replicate)
        {
            const auto source_ffn = dimension == WeightDimensionType::FFNHidden
                ? originalSharedFFNWidth(workspaceSourceRole(tensor, profile, geometry),
                    output_columns, input_columns, geometry.native_shared_ffn_width)
                : std::nullopt;
            if (dimension == WeightDimensionType::FusedQKVHeads &&
                (mode == WeightShardingMode::ColumnParallel ||
                 mode == WeightShardingMode::RowParallel))
            {
                const std::size_t gdn_rows =
                    profile.gdn_group_count > 0 &&
                            profile.gdn_time_step_rank > 0 &&
                            profile.gdn_state_size > 0
                        ? static_cast<std::size_t>(
                              2 * profile.gdn_group_count +
                              profile.gdn_time_step_rank) *
                              static_cast<std::size_t>(profile.gdn_state_size)
                        : 0u;
                const std::size_t attention_rows =
                    profile.n_heads > 0 && profile.n_kv_heads > 0 &&
                            profile.head_dim > 0
                        ? static_cast<std::size_t>(
                              profile.n_heads + 2 * profile.n_kv_heads) *
                              static_cast<std::size_t>(profile.head_dim)
                        : 0u;
                if (output_columns == gdn_rows)
                {
                    const auto assignment = GDNHeadAssignment::fromPartition(
                        profile.gdn_group_count,
                        profile.gdn_time_step_rank,
                        geometry.local_query_head_start,
                        geometry.local_query_heads,
                        profile.n_heads);
                    output_columns = assignment.localFusedRows(
                        profile.gdn_state_size);
                }
                else if (output_columns == attention_rows)
                {
                    output_columns =
                        static_cast<std::size_t>(
                            geometry.local_query_heads +
                            2 * geometry.local_kv_heads) *
                        static_cast<std::size_t>(profile.head_dim);
                }
                else
                {
                    output_columns = workspaceAxisExtent(
                        output_columns,
                        workspaceLogicalInterval(
                            dimension, profile, geometry),
                        "fused-QKV output axis");
                }
            }
            else if (mode == WeightShardingMode::InputParallel)
            {
                input_columns = workspaceAxisExtent(
                    input_columns,
                    workspaceLogicalInterval(
                        dimension, profile, geometry, source_ffn),
                    "input-parallel K axis");
            }
            else if (mode == WeightShardingMode::ColumnParallel ||
                     mode == WeightShardingMode::RowParallel)
            {
                output_columns = workspaceAxisExtent(
                    output_columns,
                    workspaceLogicalInterval(
                        dimension, profile, geometry, source_ffn),
                    "output-parallel N axis");
            }
            else if (mode != WeightShardingMode::ExpertIdApportioned)
            {
                throw std::runtime_error(
                    "Workspace encountered an unsupported weight-sharding mode");
            }
        }
    }

    return {
        .output_columns = checkedWorkspaceDimension(
            output_columns, "output columns"),
        .input_columns = checkedWorkspaceDimension(
            input_columns, "input columns"),
    };
}

/**
 * @brief Add the new residual banks to a metadata-only CUDA workspace BOM.
 * @param profile Authenticated native sources and model-family geometry.
 * @param geometry Frozen ownership, projection rows and arithmetic policy.
 * @return The aligned union of residual-only names, or zero for exact runtime plans.
 *
 * The existing metadata-only dense envelope already owns ordinary primary Q8
 * storage. It cannot describe these newly introduced residual names. Add their
 * exact factory contribution once; live CUDA admission instead merges the full
 * four-bank contract with its complete native projection inventory. Neither
 * path queries a remote device or infers policy availability from a byte total.
 */
size_t metadataCUDAQFNResidualWorkspaceBytes(
    const ModelMemoryProfile& profile, const WorkspaceMemoryGeometry& geometry, LazyWorkspaceSharding &schema)
{
    if (!geometry.device.is_cuda() || !profile.flash_next ||
        (geometry.qfn_hc_up_activation == QuantizedActivationOperandPrecision::SingleQ8 &&
         geometry.qfn_gdn_output_activation == QuantizedActivationOperandPrecision::SingleQ8 &&
         geometry.qfn_fa_output_activation == QuantizedActivationOperandPrecision::SingleQ8 &&
         geometry.qfn_gdn_qkv_activation == QuantizedActivationOperandPrecision::SingleQ8))
        return 0u;
#ifdef HAVE_CUDA
    if (geometry.runtime_device_policy_available)
        return 0u;
#endif
    const auto &sharding = schema.get();
    const int prefill_rows = checkedWorkspaceDimension(checkedMultiply(
        static_cast<std::size_t>(std::max(1, geometry.batch_size)),
        static_cast<std::size_t>(std::max(1, geometry.resident_graph_rows)),
        "QFN correction metadata prefill rows"), "QFN correction metadata prefill rows");
    const int terminal_rows = std::max(1, geometry.mtp_target_query_rows > 0
        ? geometry.mtp_target_query_rows : geometry.batch_size);
    const bool full_terminal = geometry.mtp_terminal_logits_layout ==
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
    WorkspaceRequirements additional;
    for (const auto& tensor : profile.tensors)
    {
        const auto role = workspaceSourceRole(tensor,profile,geometry);
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry) ||
            !Qwen4ExpProjectionWorkspace::selected(geometry.qfn_hc_up_activation, geometry.qfn_gdn_output_activation,
                true, role, tensor.name, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile))
            continue;
        const int rows = qwenPredictorProjectionRows(tensor, profile, geometry,
            isTerminalProjectionWeight(tensor.name) || isRetainedMTPSidecarLayer(tensor, profile, geometry)
                ? terminal_rows : prefill_rows, prefill_rows);
        const auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, sharding, full_terminal);
        if (!shape.valid())
            throw std::invalid_argument("QFN correction metadata admission requires complete native projection geometry");
        // Project the residual names from the actual source-owned contract.
        // Floating HC sources declare no Q8 banks; recomputing an unconditional
        // residual reserve here would disagree with their real graph operation.
        const auto complete=Qwen4ExpProjectionWorkspace::requirements(geometry.device,
            geometry.qfn_hc_up_activation, geometry.qfn_gdn_output_activation, true, role, tensor.name, tensor.quant_type,
            rows, shape.output_columns, shape.input_columns, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile);
        WorkspaceRequirements residual;
        for(const auto &bank:complete.buffers)
            if(bank.name==kGPUProjectionResidualQ8 || bank.name==kGPUProjectionResidualQ8Scales)
                residual.buffers.push_back(bank);
        additional.merge(residual);
    }
    return additional.total_bytes_with_alignment();
}

/**
 * @brief Resolve the flattened token and route capacities of a sparse graph.
 * @param profile Source of the graph's routing multiplicity.
 * @param geometry Explicit compact family or ordinary batch/bucket geometry.
 * @return Token rows and top-k-expanded route rows, both representable by kernels.
 * @throws std::invalid_argument for a non-positive explicit capacity or top-k.
 * @throws std::runtime_error when either capacity exceeds integer geometry.
 */
std::pair<int, int> compactRoutedExpertWorkspaceRows(
    const ModelMemoryProfile& profile, const WorkspaceMemoryGeometry& geometry)
{
    if (profile.expert_used_count <= 0 ||
        (geometry.compact_routed_expert_token_rows &&
         *geometry.compact_routed_expert_token_rows <= 0))
        throw std::invalid_argument("Compact expert workspace requires positive token rows and top-k");
    const size_t tokens = geometry.compact_routed_expert_token_rows
        ? static_cast<size_t>(*geometry.compact_routed_expert_token_rows)
        : checkedMultiply(static_cast<size_t>(std::max(1, geometry.batch_size)),
              static_cast<size_t>(std::max(1, geometry.resident_graph_rows)),
              "compact expert token rows");
    const size_t routes = checkedMultiply(tokens, static_cast<size_t>(profile.expert_used_count),
        "compact expert route rows");
    return {checkedWorkspaceDimension(tokens, "compact expert token rows"),
        checkedWorkspaceDimension(routes, "compact expert route rows")};
}

/**
 * @brief Admit the same participant-local CPU activation storage declared by stages.
 *
 * Source down matrices identify K without a format multiplier or guessed FFN
 * ratio. The existing schema resolver supplies TP slices and replicated MTP
 * shapes. All serial down operations share one named maximum-sized transform;
 * quantized projections independently merge one Q8 input-bank name.
 */
WorkspaceRequirements exactCPUProjectionWorkspaceRequirements(const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry, LazyWorkspaceSharding &schema, int groupedRows)
{
    if (!geometry.device.is_cpu())
        return {};
    WorkspaceRequirements requirements;
    const WeightShardingConfig *sharding = nullptr;
    bool has_terminal = false;
    const TensorSizeInfo *tied_embedding = nullptr;
    const int rows = checkedWorkspaceDimension(checkedMultiply(
        static_cast<size_t>(std::max(1, geometry.batch_size)),
        static_cast<size_t>(std::max(1, geometry.resident_graph_rows)), "CPU SwiGLU rows"), "CPU SwiGLU rows");
    const int projectionRows = groupedRows ? groupedRows : rows;
    const int terminalRows = groupedRows ? groupedRows : std::max({1, geometry.batch_size, geometry.mtp_target_query_rows});
    // Local ExpertOverlay work remains sparse even on the continuation. Its
    // per-route bank is merged by name with dense scratch, never added as an
    // independently guessed reserve. Explicit capacities are already batched.
    const int compact_expert_rows = geometry.compact_routed_expert_token_rows
        ? compactRoutedExpertWorkspaceRows(profile, geometry).second : 0;
    for (const auto &tensor : profile.tensors)
    {
        if (WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry))
        {
            has_terminal = has_terminal || isTerminalProjectionWeight(tensor.name);
            if ((workspaceSourceRole(tensor,profile,geometry)==WeightRole::Embedding) && isQuantizedMatrixWeight(tensor))
                tied_embedding = &tensor;
        }
        if (WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry) &&
            isQuantizedMatrixWeight(tensor) && !(workspaceSourceRole(tensor,profile,geometry)==WeightRole::Embedding))
        {
            const bool terminal = isTerminalProjectionWeight(tensor.name);
            if (profile.architecture == "nemochonk" && !terminal)
                continue;
            if (!sharding)
                sharding = &schema.get();
            const auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, *sharding,
                geometry.mtp_terminal_logits_layout == MTPTerminalLogitsLayout::FullVocabularyPerParticipant);
            if (!shape.valid())
                throw std::runtime_error("CPU Q8 admission requires complete projection geometry");
            const int ordinary_rows = terminal ||
                isRetainedMTPSidecarLayer(tensor, profile, geometry)
                ? terminalRows : projectionRows;
            const int execution_rows=qwenPredictorProjectionRows(tensor,profile,geometry,ordinary_rows,projectionRows);
            const auto serial_shape = localWorkspaceMatrixShape(tensor, profile, geometry, *sharding, false);
            requirements.merge(Qwen4ExpProjectionWorkspace::requirements(geometry.device,
                geometry.qfn_hc_up_activation,geometry.qfn_gdn_output_activation,profile.flash_next.has_value(),workspaceSourceRole(tensor,profile,geometry),
                tensor.name,tensor.quant_type,execution_rows,shape.output_columns,shape.input_columns, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile));
            requirements.merge(CPUProjectionWorkspaceContract::sourceNative(tensor.quant_type,
                {.rows = isRoutedExpertWeight(tensor.name)
                     ? (compact_expert_rows > 0 ? compact_expert_rows
                          : std::max(execution_rows, profile.expert_used_count)) : execution_rows,
                 .n = shape.output_columns, .k = shape.input_columns,
                 .serial_n = terminal ? serial_shape.output_columns : 0,
                 .workers = geometry.device_compute_units, .execution = geometry.cpu_execution,
                 .numerical_policy = isRoutedExpertWeight(tensor.name)
                     ? CPUProjectionNumericalPolicy::GPUAlignedExpert : CPUProjectionNumericalPolicy::BackendNative}));
        }
        if (profile.architecture == "nemochonk")
            continue;
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry) ||
            !(tensor.name.ends_with(".ffn_down.weight") ||
              tensor.name.ends_with(".ffn_down_shexp.weight") ||
              tensor.name.ends_with(".ffn_down_exps.weight")))
            continue;
        if (!sharding)
            sharding = &schema.get();
        const auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, *sharding, false);
        if (!shape.valid())
            throw std::runtime_error("CPU SwiGLU admission requires a complete down-projection shape");
        requirements.merge(cpuSwiGLUWorkspaceRequirements(
            isRoutedExpertWeight(tensor.name) && compact_expert_rows > 0
                ? compact_expert_rows
                : (isRetainedMTPSidecarLayer(tensor, profile, geometry)
                    ? std::max(1, geometry.mtp_target_query_rows) : projectionRows),
            shape.input_columns));
    }
    if (weightScopeOwnsTerminal(geometry.weight_components) && !has_terminal && tied_embedding)
    {
        // Tied embeddings act as a terminal GEMM only at sampling time. Price
        // terminal rows, not vocabulary-sized embedding gather capacity.
        if (!sharding)
            sharding = &schema.get();
        auto terminal = *tied_embedding;
        terminal.name = "output.weight";
        const auto shape = localWorkspaceMatrixShape(terminal, profile, geometry, *sharding,
            geometry.mtp_terminal_logits_layout == MTPTerminalLogitsLayout::FullVocabularyPerParticipant);
        if (!shape.valid())
            throw std::runtime_error("CPU tied-output admission requires complete projection geometry");
        const auto serial_shape = localWorkspaceMatrixShape(terminal, profile, geometry, *sharding, false);
        requirements.merge(CPUProjectionWorkspaceContract::sourceNative(terminal.quant_type,
            {.rows = terminalRows,
             .n = shape.output_columns, .k = shape.input_columns, .serial_n = serial_shape.output_columns,
             .workers = geometry.device_compute_units, .execution = geometry.cpu_execution}));
    }
    if (profile.flash_next && groupedRows == 0)
    {
        // Retained Qwen4Exp M=1 CPU megakernels (GDN, QSA, FFN, MTP0) declare
        // cpu_megakernel_rounded_a and cpu_megakernel_ffn_routed_scratch inside
        // the serial workspace family. Quote them from the same shared contract
        // whenever this participant owns real Qwen4Exp projection payloads (K > 0)
        // so --no-mtp admits the exact physical family requirement without
        // inflating metadata-only (K == 0) synthetic estimator fixtures.
        std::size_t max_float_k = 0;
        bool has_routed = false;
        for (const auto &tensor : profile.tensors)
        {
            if (tensor.K == 0 || !WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry))
                continue;
            if (tensor.K > max_float_k)
                max_float_k = tensor.K;
            if (isRoutedExpertWeight(tensor.name))
                has_routed = true;
        }
        if (max_float_k > 0 || has_routed)
        {
            max_float_k = std::max(max_float_k, static_cast<std::size_t>(std::max({profile.d_model, profile.d_ff,
                profile.expert_feed_forward_length})));
            const std::size_t expert_inter = profile.expert_feed_forward_length > 0
                ? static_cast<std::size_t>(profile.expert_feed_forward_length) : std::size_t{0};
            const std::size_t top_k = profile.expert_used_count > 0
                ? static_cast<std::size_t>(profile.expert_used_count) : std::size_t{0};
            requirements.merge(qwen4ExpCPUMegakernelWorkspaceRequirements(
                max_float_k, top_k, expert_inter,
                static_cast<std::size_t>(std::max(0, profile.d_model)), has_routed));
        }
    }
    return requirements;
}

/** @brief What the output stage of a CPU participant keeps between graphs. It shares no bytes with invocation scratch. */
size_t cpuTerminalWorkspaceBytes(const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry, LazyWorkspaceSharding &schema)
{
    const TensorSizeInfo *head = nullptr, *embedding = nullptr;
    for (const auto &tensor : profile.tensors)
    {
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry)) continue;
        if (isTerminalProjectionWeight(tensor.name)) head = &tensor;
        else if (workspaceSourceRole(tensor, profile, geometry) == WeightRole::Embedding) embedding = &tensor;
    }
    if (!head && !(embedding && weightScopeOwnsTerminal(geometry.weight_components))) return 0u;
    auto terminal = head ? *head : *embedding;
    terminal.name = "output.weight";
    const auto shape = localWorkspaceMatrixShape(terminal, profile, geometry, schema.get(),
        geometry.mtp_terminal_logits_layout == MTPTerminalLogitsLayout::FullVocabularyPerParticipant);
    if (!shape.valid()) throw std::runtime_error("CPU output admission requires complete projection geometry");
    // Only the predictor of Qwen4exp screens a draft shortlist, and not in a server: Qwen4ExpPredictorGraph.cpp.
    const bool drafts = profile.flash_next.has_value() && !geometry.paged_serving_state && geometry.mtp_target_query_rows > 0 &&
        shape.output_columns >= kLMHeadShadowMinVocabShard;
    return cpu::lm_head_shadow::terminalWorkspaceRequirements(shape.output_columns, drafts, drafts).total_bytes_with_alignment();
}

/** @brief Quote target and DSpark invocation scratch with the native serial layout compiler. */
size_t exactCPUProjectionWorkspaceBytes(const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry, LazyWorkspaceSharding &schema)
{
    const auto &paired = geometry.dspark_cpu_workspace;
    if (paired)
    {
        paired->requireOriginal(profile, geometry.device, geometry.max_context_rows);
        if (!geometry.device.is_cpu() || geometry.total_shards != 1 || geometry.batch_size != 1 ||
            geometry.first_layer != 0 || (geometry.last_layer != -1 && geometry.last_layer != profile.mainLayerCount() - 1) ||
            geometry.apportioned_routed_experts || geometry.compact_routed_expert_token_rows || geometry.mtp_target_query_rows ||
            geometry.generation_request_capacity != 1 || geometry.weight_components != WeightComponentScope::EmbeddingAndTerminal)
            throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace requires the original serial continuation family");
    }
    if (!geometry.device.is_cpu()) return 0u;
    auto target = exactCPUProjectionWorkspaceRequirements(profile, geometry, schema, 0);
    if (!paired) return target.total_bytes_with_alignment();

    const int workers = geometry.device_compute_units;
    const auto execution = geometry.cpu_execution;
    const int width = paired->targetWidth();
    target.cpu_grouped_moe_storage = std::make_shared<const CPUGroupedMoEStorageLayout>(CPUGroupedMoEStorageLayout::declare(
        std::max(geometry.resident_graph_rows, width), profile.d_model, profile.expert_feed_forward_length,
        profile.expert_count, profile.expert_used_count, geometry.device));
    // Exact CPU leaves share a dead-on-handoff invocation ABI. Do not merge
    // by name any backing whose contents may outlive its graph invocation.
    std::vector<WorkspaceRequirements> participants;
    const auto append = [&](WorkspaceRequirements requirements) {
        for (const auto &buffer : requirements.buffers)
            if ((buffer.name != kCPUProjectionQ8 && buffer.name != kCPUProjectionPartials && buffer.name != kCPUSwiGLUInput) ||
                buffer.alignment != 64 || buffer.regime != WorkspaceExecutionRegime::Any ||
                buffer.content_lifetime != WorkspaceContentLifetime::ParticipantExecution)
                throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace has a foreign scratch identity: " + buffer.name);
        participants.push_back(std::move(requirements));
    };
    target.merge(paired->contextRequirements(paired->prefillSuffixRows(geometry.resident_graph_rows), workers, execution));
    append(std::move(target));
    append(paired->draftRequirements(workers, execution));
    for (int rows = 1; rows <= width; ++rows)
    {
        append(exactCPUProjectionWorkspaceRequirements(profile, geometry, schema, rows));
        append(paired->contextRequirements(rows, workers, execution));
    }
    const auto layout = DeviceWorkspaceManager::planSerialFamily(participants);
    if (!layout.valid())
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU workspace family: " + layout.error);
    return layout.totalPhysicalBytes();
}

/** @return Original exact source without repeated directory scans on retained-source inputs. */
const TensorSizeInfo *findWorkspaceTensor(const ModelMemoryProfile &profile,std::string_view name,const WorkspaceMemoryGeometry &geometry) {
    if(geometry.source_tensor_index) { geometry.source_tensor_index->requireProfile(profile);return geometry.source_tensor_index->findTensor(name); }
    const auto found=std::find_if(profile.tensors.begin(),profile.tensors.end(),[&](const auto &tensor){return tensor.name==name;});
    return found==profile.tensors.end()?nullptr:&*found;
}

/** @brief Find one exact layer-local matrix suffix in the metadata inventory. */
const TensorSizeInfo* findLayerWorkspaceTensor(
    const ModelMemoryProfile& profile,
    int layer,
    std::string_view suffix,const WorkspaceMemoryGeometry &geometry)
{
    if(geometry.source_tensor_index) {
        geometry.source_tensor_index->requireProfile(profile);
        return geometry.source_tensor_index->findLayerTensor(layer,suffix);
    }
    const auto found = std::find_if(
        profile.tensors.begin(),
        profile.tensors.end(),
        [&](const TensorSizeInfo& candidate)
        {
            return candidate.layer_index == layer &&
                   candidate.name.ends_with(suffix);
        });
    return found == profile.tensors.end() ? nullptr : &*found;
}

/**
 * @brief Price ROCm's exact codebook-independent quantized GEMM name set.
 *
 * Each source matrix contributes its real participant-local N/K geometry.
 * Requirements merge by stable name exactly as graph construction does. Fused
 * QKV, GDN, gate/up, and routed-expert bundles additionally declare the
 * simultaneous scatter bank used by their side-stream transaction.
 */
size_t exactROCmQuantizedGemmWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry, LazyWorkspaceSharding &schema)
{
    if (!geometry.device.is_rocm())
        return 0u;

    const auto &sharding = schema.get();
    const int prefill_rows = checkedWorkspaceDimension(
        checkedMultiply(
            static_cast<std::size_t>(std::max(1, geometry.batch_size)),
            static_cast<std::size_t>(std::max(1, geometry.resident_graph_rows)),
            "ROCm prefill rows"),
        "ROCm prefill rows");
    const int compact_expert_rows = geometry.compact_routed_expert_token_rows
        ? compactRoutedExpertWorkspaceRows(profile, geometry).second : 0;
    const int terminal_rows = std::max(
        1,
        geometry.mtp_target_query_rows > 0
            ? geometry.mtp_target_query_rows
            : geometry.batch_size);
    const bool full_terminal =
        geometry.mtp_terminal_logits_layout ==
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;

    WorkspaceRequirements requirements;
    bool has_explicit_terminal = false;
    const TensorSizeInfo* tied_embedding = nullptr;
    for (const auto& tensor : profile.tensors)
    {
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry))
            continue;
        if ((workspaceSourceRole(tensor,profile,geometry)==WeightRole::Embedding))
        {
            if (isQuantizedMatrixWeight(tensor))
                tied_embedding = &tensor;
            continue;
        }
        if (!isQuantizedMatrixWeight(tensor))
            continue;

        const bool terminal = isTerminalProjectionWeight(tensor.name);
        has_explicit_terminal = has_explicit_terminal || terminal;
        if (profile.architecture == "nemochonk" && !terminal)
            continue;
        if (geometry.rocm_qfn_persistent_megakernels && profile.flash_next &&
            isRoutedExpertWeight(tensor.name))
        {
            continue;
        }
        const bool mtp_sidecar = isRetainedMTPSidecarLayer(
            tensor, profile, geometry);
        int projection_rows=qwenPredictorProjectionRows(tensor,profile,geometry,
            terminal || mtp_sidecar ? terminal_rows : prefill_rows,prefill_rows);
        // A continuation also retains the one-row-per-route expert endpoint.
        // Its prepared kernels share these stable names with direct execution;
        // admit the wider invocation before either graph publishes addresses.
        if (isRoutedExpertWeight(tensor.name))
            projection_rows = std::max(projection_rows, compact_expert_rows);
        const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
            tensor, profile, geometry, sharding, full_terminal);
        if (!shape.valid())
            continue;
        logVramBomLine(
            "workspace_admission_rocm_projection",
            "device=" + geometry.device.toString() +
                " tensor=" + tensor.name +
                " rows=" +
                std::to_string(projection_rows) +
                " output_columns=" +
                std::to_string(shape.output_columns) +
                " input_columns=" +
                std::to_string(shape.input_columns) +
                " terminal=" + (terminal ? "true" : "false"));
        requirements.merge(Qwen4ExpProjectionWorkspace::requirements(geometry.device,
            geometry.qfn_hc_up_activation,geometry.qfn_gdn_output_activation,profile.flash_next.has_value(),workspaceSourceRole(tensor,profile,geometry),
            tensor.name,tensor.quant_type,projection_rows,shape.output_columns,shape.input_columns, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile));
        requirements.merge(
            rocm::quantized_gemm_workspace::projectionRequirements(
                projection_rows,
                shape.output_columns,
                shape.input_columns));
    }

    if (weightScopeOwnsTerminal(geometry.weight_components) && !has_explicit_terminal && tied_embedding)
    {
        TensorSizeInfo terminal = *tied_embedding;
        terminal.name = "output.weight";
        const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
            terminal, profile, geometry, sharding, full_terminal);
        requirements.merge(
            rocm::quantized_gemm_workspace::projectionRequirements(
                terminal_rows,
                shape.output_columns,
                shape.input_columns));
    }

    std::vector<int> fused_columns;
    for (const auto& anchor : profile.tensors)
    {
        if (profile.architecture == "nemochonk")
            break;
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(anchor, profile, geometry) ||
            !isQuantizedMatrixWeight(anchor))
        {
            continue;
        }

        fused_columns.clear();
        if (anchor.name.ends_with(".attn_qkv.weight"))
        {
            constexpr std::array<std::string_view, 4> suffixes = {
                ".attn_qkv.weight",
                ".attn_gate.weight",
                ".ssm_alpha.weight",
                ".ssm_beta.weight"};
            for (const std::string_view suffix : suffixes)
            {
                const TensorSizeInfo* member = findLayerWorkspaceTensor(
                    profile, anchor.layer_index, suffix,geometry);
                if (!member)
                {
                    fused_columns.clear();
                    break;
                }
                const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                    *member, profile, geometry, sharding, false);
                if (!shape.valid())
                {
                    fused_columns.clear();
                    break;
                }
                fused_columns.push_back(shape.output_columns);
            }
        }
        else if (anchor.name.ends_with(".attn_q.weight"))
        {
            constexpr std::array<std::string_view, 3> suffixes = {
                ".attn_q.weight",
                ".attn_k.weight",
                ".attn_v.weight"};
            for (const std::string_view suffix : suffixes)
            {
                const TensorSizeInfo* member = findLayerWorkspaceTensor(
                    profile, anchor.layer_index, suffix,geometry);
                if (!member)
                {
                    fused_columns.clear();
                    break;
                }
                const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                    *member, profile, geometry, sharding, false);
                if (!shape.valid())
                {
                    fused_columns.clear();
                    break;
                }
                fused_columns.push_back(shape.output_columns);
            }
        }
        else if (anchor.name.ends_with(".ffn_gate_exps.weight"))
        {
            const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                anchor, profile, geometry, sharding, false);
            fused_columns.assign(
                static_cast<std::size_t>(
                    std::max(1, profile.expert_used_count)) * 2u,
                shape.output_columns);
        }
        else if (anchor.name.find(".ffn_gate") != std::string::npos &&
                 anchor.name.ends_with(".weight"))
        {
            std::string up_name = anchor.name;
            const std::size_t gate = up_name.find(".ffn_gate");
            up_name.replace(gate, std::string_view(".ffn_gate").size(),
                            ".ffn_up");
            const auto *up = findWorkspaceTensor(profile,up_name,geometry);
            if (up)
            {
                const WorkspaceMatrixShape gate_shape =
                    localWorkspaceMatrixShape(
                        anchor, profile, geometry, sharding, false);
                const WorkspaceMatrixShape up_shape =
                    localWorkspaceMatrixShape(
                        *up, profile, geometry, sharding, false);
                fused_columns = {
                    gate_shape.output_columns,
                    up_shape.output_columns};
            }
        }

        if (!fused_columns.empty())
        {
            WorkspaceRequirements fused_requirements;
            const int fused_rows = isRetainedMTPSidecarLayer(
                                       anchor, profile, geometry)
                                       ? terminal_rows
                                       : prefill_rows;
            rocm::quantized_gemm_workspace::appendFusedProjectionRequirements(
                fused_requirements, fused_rows, fused_columns);
            /*
             * Every layer binds the same stable fused-scatter ABI name. The
             * runtime workspace allocator canonicalizes that name across
             * graph consumers and publishes only the widest extent. Preserve
             * that ownership rule during metadata admission: appending
             * directly to the aggregate would charge one physical buffer per
             * layer even though no such allocations exist at materialization.
             */
            requirements.merge(fused_requirements);
        }
    }

    return requirements.total_bytes_with_alignment();
}

/**
 * @brief Price CUDA quantized GEMM scratch from the live dispatch authority.
 *
 * Unlike ROCm's codebook-independent descriptor contract, CUDA NativeQuantised
 * prefill workspace depends on the exact GPU launch policy and source
 * arithmetic codebook.  Production local admission is late enough to query
 * that policy.  Metadata-only callers deliberately keep using the documented
 * device-free envelope rather than probing a GPU that they do not own.
 */
size_t exactCUDAQuantizedGemmWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry, LazyWorkspaceSharding &schema)
{
#ifndef HAVE_CUDA
    (void)profile;
    (void)geometry;
    (void)schema;
    return 0u;
#else
    if (!geometry.device.is_cuda() ||
        !geometry.runtime_device_policy_available)
    {
        return 0u;
    }

    const auto &sharding = schema.get();
    const int prefill_rows = checkedWorkspaceDimension(
        checkedMultiply(
            static_cast<std::size_t>(std::max(1, geometry.batch_size)),
            static_cast<std::size_t>(
                std::max(1, geometry.resident_graph_rows)),
            "CUDA prefill rows"),
        "CUDA prefill rows");
    const int compact_expert_rows = geometry.compact_routed_expert_token_rows
        ? compactRoutedExpertWorkspaceRows(profile, geometry).second : 0;
    const int terminal_rows = std::max(
        1,
        geometry.mtp_target_query_rows > 0
            ? geometry.mtp_target_query_rows
            : geometry.batch_size);
    const bool full_terminal =
        geometry.mtp_terminal_logits_layout ==
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;

    const auto nativeCodebooks = [](const TensorSizeInfo& tensor)
        -> std::optional<cuda::quantized_gemm_workspace::NativeCodebooks>
    {
        const auto* format =
            native_quantised_formats::forQuantType(tensor.quant_type);
        if (!format)
        {
            throw std::runtime_error(
                "CUDA workspace admission has no NativeQuantised codebook for " +
                tensor.quant_type + " tensor " + tensor.name);
        }
        const std::uint8_t codebook =
            canonicalDeviceVnniCodebookId(*format);
        return cuda::quantized_gemm_workspace::NativeCodebooks{
            .execution = codebook,
            .arithmetic = canonicalDeviceVnniCodebookId(format->codebook_id),
        };
    };

    const int ordinary_terminal_rows = std::max(
        1,
        geometry.ordinary_terminal_projection.resolveForSequence(
            geometry.batch_size,
            std::max(1, geometry.resident_graph_rows)));
    const int compact_decode_rows = std::max(
        1,
        geometry.mtp_target_query_rows > 0
            ? geometry.mtp_target_query_rows
            : geometry.batch_size);
    const auto mergeFilteredRegime = [](
        WorkspaceRequirements& dst,
        WorkspaceRequirements src,
        WorkspaceExecutionRegime dropped)
    {
        std::erase_if(src.buffers, [dropped](const WorkspaceDescriptor& desc) {
            return desc.regime == dropped;
        });
        dst.merge(src);
    };

    WorkspaceRequirements prefill_requirements;
    WorkspaceRequirements decode_requirements;
    const auto hardware_binding = geometry.device_compute_units != 0
        ? cuda::NativeQuantisedWorkspaceHardware::checked(geometry.device.ordinal, geometry.device_compute_units)
        : cuda::NativeQuantisedWorkspaceHardware::withoutSMObservation(geometry.device.ordinal);
    bool has_explicit_terminal = false;
    const TensorSizeInfo* tied_embedding = nullptr;
    for (const auto& tensor : profile.tensors)
    {
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry))
            continue;
        if ((workspaceSourceRole(tensor,profile,geometry)==WeightRole::Embedding))
        {
            if (isQuantizedMatrixWeight(tensor))
                tied_embedding = &tensor;
            continue;
        }
        if (!WorkspaceMemoryEstimator::ownsGenericCUDAQuantizedProjectionSource(tensor, profile, geometry))
            continue;

        const bool terminal = isTerminalProjectionWeight(tensor.name);
        has_explicit_terminal = has_explicit_terminal || terminal;
        if (profile.architecture == "nemochonk" && !terminal)
            continue;
        const bool mtp_sidecar = isRetainedMTPSidecarLayer(
            tensor, profile, geometry);
        // Stationary TensorSharded CUDA QFN lowers every main-layer non-PLE
        // projection (GDN, QSA, HC, shared/routed MoE) and every 1L MTP sidecar
        // FFN/MoE projection (matching line 1578 & Qwen4ExpPredictorGraph.cpp)
        // into persistent cooperative megakernels with their own overlaid
        // scratch bank, never instantiating standalone CUDAQuantisedGemmKernel
        // scratch for those layers.
        const bool ffn_only = mtp_sidecar || geometry.paged_serving_state;
        if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next &&
            !terminal && tensor.layer_index >= 0 &&
            tensor.name.find("ple") == std::string::npos &&
            (!ffn_only || isRoutedExpertWeight(tensor.name) ||
             tensor.name.find(".ffn_") != std::string::npos))
        {
            continue;
        }
        int decode_proj_rows = qwenPredictorProjectionRows(
            tensor, profile, geometry,
            terminal || mtp_sidecar ? terminal_rows : compact_decode_rows,
            compact_decode_rows);
        int prefill_proj_rows = terminal
            ? ordinary_terminal_rows
            : qwenPredictorProjectionRows(
                  tensor, profile, geometry,
                  mtp_sidecar ? terminal_rows : prefill_rows, prefill_rows);
        // CUDA and ROCm retain the same compact endpoint row ownership. Only
        // the requirement factory's device-specific dispatch policy differs.
        if (isRoutedExpertWeight(tensor.name))
        {
            prefill_proj_rows = std::max(prefill_proj_rows, compact_expert_rows);
            decode_proj_rows = std::max(decode_proj_rows, compact_expert_rows);
        }
        const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
            tensor, profile, geometry, sharding, full_terminal);
        if (!shape.valid())
            continue;
        const auto codebooks = nativeCodebooks(tensor);
        logVramBomLine(
            "workspace_admission_cuda_projection",
            "device=" + geometry.device.toString() +
                " tensor=" + tensor.name +
                " rows=" + std::to_string(terminal || mtp_sidecar ? decode_proj_rows : prefill_proj_rows) +
                " output_columns=" +
                std::to_string(shape.output_columns) +
                " input_columns=" +
                std::to_string(shape.input_columns) +
                " terminal=" + (terminal ? "true" : "false"));
        const bool allow_concurrent_prefill =
            !(geometry.cuda_qfn_persistent_megakernels && profile.flash_next && !geometry.paged_serving_state);
        if (!mtp_sidecar ||
            (geometry.cuda_qfn_persistent_megakernels &&
             prefill_proj_rows > terminal_rows))
        {
            mergeFilteredRegime(
                prefill_requirements,
                Qwen4ExpProjectionWorkspace::requirements(geometry.device,
                    geometry.qfn_hc_up_activation,geometry.qfn_gdn_output_activation,profile.flash_next.has_value(),workspaceSourceRole(tensor,profile,geometry),
                    tensor.name,tensor.quant_type,prefill_proj_rows,shape.output_columns,shape.input_columns, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile),
                WorkspaceExecutionRegime::CompactDecodeOnly);
            mergeFilteredRegime(
                prefill_requirements,
                cuda::quantized_gemm_workspace::projectionRequirements(
                    prefill_proj_rows,
                    shape.output_columns,
                    shape.input_columns,
                    hardware_binding,
                    codebooks,
                    allow_concurrent_prefill),
                WorkspaceExecutionRegime::CompactDecodeOnly);
        }
        mergeFilteredRegime(
            decode_requirements,
            Qwen4ExpProjectionWorkspace::requirements(geometry.device,
                geometry.qfn_hc_up_activation,geometry.qfn_gdn_output_activation,profile.flash_next.has_value(),workspaceSourceRole(tensor,profile,geometry),
                tensor.name,tensor.quant_type,decode_proj_rows,shape.output_columns,shape.input_columns, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile),
            WorkspaceExecutionRegime::PrefillOnly);
        mergeFilteredRegime(
            decode_requirements,
            cuda::quantized_gemm_workspace::projectionRequirements(
                decode_proj_rows,
                shape.output_columns,
                shape.input_columns,
                hardware_binding,
                codebooks,
                allow_concurrent_prefill),
            WorkspaceExecutionRegime::PrefillOnly);
    }

    if (weightScopeOwnsTerminal(geometry.weight_components) && !has_explicit_terminal && tied_embedding)
    {
        TensorSizeInfo terminal = *tied_embedding;
        terminal.name = "output.weight";
        const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
            terminal, profile, geometry, sharding, full_terminal);
        const auto codebooks = nativeCodebooks(terminal);
        mergeFilteredRegime(
            prefill_requirements,
            cuda::quantized_gemm_workspace::projectionRequirements(
                ordinary_terminal_rows,
                shape.output_columns,
                shape.input_columns,
                hardware_binding,
                codebooks),
            WorkspaceExecutionRegime::CompactDecodeOnly);
        mergeFilteredRegime(
            decode_requirements,
            cuda::quantized_gemm_workspace::projectionRequirements(
                terminal_rows,
                shape.output_columns,
                shape.input_columns,
                hardware_binding,
                codebooks),
            WorkspaceExecutionRegime::PrefillOnly);
    }

    for (const auto& anchor : profile.tensors)
    {
        if (profile.architecture == "nemochonk")
            break;
        if (!WorkspaceMemoryEstimator::ownsGenericCUDAQuantizedProjectionSource(anchor, profile, geometry))
            continue;
        if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next &&
            (!(isRetainedMTPSidecarLayer(anchor, profile, geometry) || geometry.paged_serving_state) ||
             isRoutedExpertWeight(anchor.name) ||
             anchor.name.find(".ffn_") != std::string::npos))
        {
            continue;
        }

        std::vector<int> fused_columns;
        if (anchor.name.ends_with(".attn_qkv.weight"))
        {
            constexpr std::array<std::string_view, 4> suffixes = {
                ".attn_qkv.weight",
                ".attn_gate.weight",
                ".ssm_alpha.weight",
                ".ssm_beta.weight"};
            for (const std::string_view suffix : suffixes)
            {
                const TensorSizeInfo* member = findLayerWorkspaceTensor(
                    profile, anchor.layer_index, suffix,geometry);
                if (!member)
                {
                    fused_columns.clear();
                    break;
                }
                const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                    *member, profile, geometry, sharding, false);
                if (!shape.valid() || member->K != anchor.K)
                {
                    fused_columns.clear();
                    break;
                }
                fused_columns.push_back(shape.output_columns);
            }
        }
        else if (anchor.name.ends_with(".attn_q.weight"))
        {
            constexpr std::array<std::string_view, 3> suffixes = {
                ".attn_q.weight",
                ".attn_k.weight",
                ".attn_v.weight"};
            for (const std::string_view suffix : suffixes)
            {
                const TensorSizeInfo* member = findLayerWorkspaceTensor(
                    profile, anchor.layer_index, suffix,geometry);
                if (!member)
                {
                    fused_columns.clear();
                    break;
                }
                const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                    *member, profile, geometry, sharding, false);
                if (!shape.valid() || member->K != anchor.K)
                {
                    fused_columns.clear();
                    break;
                }
                fused_columns.push_back(shape.output_columns);
            }
        }
        else if (anchor.name.ends_with(".ffn_gate_exps.weight"))
        {
            const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                anchor, profile, geometry, sharding, false);
            fused_columns.assign(
                static_cast<std::size_t>(
                    std::max(1, profile.expert_used_count)) * 2u,
                shape.output_columns);
        }
        else if (anchor.name.find(".ffn_gate") != std::string::npos &&
                 anchor.name.ends_with(".weight"))
        {
            std::string up_name = anchor.name;
            const std::size_t gate = up_name.find(".ffn_gate");
            up_name.replace(
                gate, std::string_view(".ffn_gate").size(), ".ffn_up");
            const auto up = std::find_if(
                profile.tensors.begin(),
                profile.tensors.end(),
                [&](const TensorSizeInfo& candidate)
                { return candidate.name == up_name; });
            if (up != profile.tensors.end() && up->K == anchor.K)
            {
                const WorkspaceMatrixShape gate_shape =
                    localWorkspaceMatrixShape(
                        anchor, profile, geometry, sharding, false);
                const WorkspaceMatrixShape up_shape =
                    localWorkspaceMatrixShape(
                        *up, profile, geometry, sharding, false);
                fused_columns = {
                    gate_shape.output_columns,
                    up_shape.output_columns};
            }
        }

        if (!fused_columns.empty())
        {
            const int fused_rows = isRetainedMTPSidecarLayer(
                                       anchor, profile, geometry)
                                       ? terminal_rows
                                       : compact_decode_rows;
            WorkspaceRequirements fused_requirements;
            cuda::quantized_gemm_workspace::
                appendFusedProjectionRequirements(
                    fused_requirements,
                    fused_rows,
                    fused_columns,
                    checkedWorkspaceDimension(
                        anchor.K, "CUDA fused projection K"));
            /*
             * A retained graph binds one stable fused-scatter arena name.
             * Every layer may require a different extent, but those layers
             * execute serially and DeviceWorkspaceManager materializes only
             * the widest named buffer.  Merge the layer-local declaration into
             * the compact-decode regime matching WorkspaceAllocator.
             */
            mergeFilteredRegime(
                decode_requirements,
                std::move(fused_requirements),
                WorkspaceExecutionRegime::PrefillOnly);
        }
    }

    // Match runtime WorkspaceAllocator::SerialDeviceFamilyLargestParticipant:
    // PrefillOnly and CompactDecodeOnly regimes execute serially and overlay
    // one physical arena sized for the larger complete regime.
    return std::max(
        prefill_requirements.total_bytes_with_alignment(),
        decode_requirements.total_bytes_with_alignment());
#endif
}

/**
 * @brief Compose the exact ROCm GEMM ABI for both routed endpoint graph forms.
 *
 * A mapped GPU follower retains `MoEExpertComputeStage`: its gate projection
 * owns the ordinary NativeQuantised buffers and anchors the simultaneous gate/up
 * side-stream arena.  A compact boundary follower retains
 * `MoELocalExpertStage`, which queries gate, up, and down projections
 * independently after flattening one row per route.  Production may retain
 * either endpoint form for the same admitted device, so this metadata-only
 * composition mirrors both stage declarations by stable workspace name.
 *
 * Every quantized GGUF codebook reaches the same prepared NativeQuantised ABI.
 * Floating ROCm projections need only the three bounded device pointer arrays;
 * their scalar type does not change that graph-captured address contract.
 */
WorkspaceRequirements rocmRoutedExpertGemmRequirements(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,
    int direct_rows,
    int compact_rows)
{
    WorkspaceRequirements direct;
    WorkspaceRequirements compact;
    bool quantized_gate_anchor = false;
    bool floating_gate_anchor = false;
    bool floating_compact_projection = false;

    const WeightShardingConfig sharding =
        SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture);
    for (const TensorSizeInfo& tensor : profile.tensors)
    {
        if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry) ||
            !isRoutedExpertWeight(tensor.name))
        {
            continue;
        }

        const bool gate = tensor.name.ends_with(".ffn_gate_exps.weight");
        if (isQuantizedMatrixWeight(tensor))
        {
            const WorkspaceMatrixShape shape = localWorkspaceMatrixShape(
                tensor, profile, geometry, sharding,
                /*force_full_terminal=*/false);
            if (!shape.valid())
            {
                throw std::runtime_error(
                    "ROCm routed-expert workspace cannot recover a prepared matrix shape from " +
                    tensor.name);
            }

            compact.merge(
                rocm::quantized_gemm_workspace::projectionRequirements(
                    compact_rows,
                    shape.output_columns,
                    shape.input_columns));
            if (gate)
            {
                quantized_gate_anchor = true;
                direct.merge(
                    rocm::quantized_gemm_workspace::projectionRequirements(
                        direct_rows,
                        shape.output_columns,
                        shape.input_columns));
            }
        }
        else if (isFloatingWeight(tensor))
        {
            floating_compact_projection = true;
            floating_gate_anchor = floating_gate_anchor || gate;
        }
    }

    if (quantized_gate_anchor)
    {
        const std::vector<int> fused_columns(
            static_cast<std::size_t>(profile.expert_used_count) * 2u,
            profile.expert_feed_forward_length);
        rocm::quantized_gemm_workspace::appendFusedProjectionRequirements(
            direct, direct_rows, fused_columns);
    }

    const auto append_floating_pointer_abi = [](WorkspaceRequirements& target)
    {
        target.buffers.push_back({
            floating_gemm_abi::kROCmBlasMatmulWorkspace,
            floating_gemm_abi::kBlasMatmulWorkspaceBytes, 256, true});
        const std::size_t bytes =
            floating_gemm_abi::kMaxBatchedProjections * sizeof(float*);
        target.buffers.push_back({
            GemmWorkspaceBuffers::ROCM_FP32_BATCH_A_PTRS,
            bytes, 256, true});
        target.buffers.push_back({
            GemmWorkspaceBuffers::ROCM_FP32_BATCH_B_PTRS,
            bytes, 256, true});
        target.buffers.push_back({
            GemmWorkspaceBuffers::ROCM_FP32_BATCH_C_PTRS,
            bytes, 256, true});
    };
    if (floating_gate_anchor)
        append_floating_pointer_abi(direct);
    if (floating_compact_projection)
        append_floating_pointer_abi(compact);

    direct.merge(compact);
    return direct;
}

/**
 * @brief Find the widest local floating projection in an assigned layer range.
 *
 * GGUF routed-expert parents add an expert axis outside K, so remove that axis
 * before interpreting output columns. Tensor-parallel output shards divide N;
 * reduction shards keep the complete N and only divide K. ExpertOverlay owner
 * slices retain whole experts and therefore never divide their projection N.
 */
size_t maximumFloatingProjectionColumns(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,
    bool routed_only, LazyWorkspaceSharding &schema)
{
    size_t maximum = 0;
    const WeightShardingConfig *sharding = nullptr;
    if (geometry.total_shards > 1)
    {
        sharding = &schema.get();
    }
    for (const auto& tensor : profile.tensors)
    {
        const bool routed = isRoutedExpertWeight(tensor.name);
        if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next &&
            tensor.layer_index >= 0 &&
            tensor.name.find("ple") == std::string::npos &&
            (!(isRetainedMTPSidecarLayer(tensor, profile, geometry) || geometry.paged_serving_state) ||
             routed || tensor.name.find(".ffn_") != std::string::npos))
        {
            continue;
        }
        if (tensor.layer_index < geometry.first_layer ||
            tensor.layer_index > geometry.last_layer ||
            (routed_only && !routed) ||
            (!isFloatingWeight(tensor) && PreparedWeightRepresentationContract::resolve(
                workspaceSourceRole(tensor,profile,geometry), tensor.quant_type, tensor.name, profile.architecture,
                geometry.planning_policy.gdn_projection_arithmetic, geometry.planning_policy.moe_router_arithmetic) == ModelPreparedWeightRepresentation::SourceNative) ||
            tensor.K == 0 || tensor.elements < tensor.K)
        {
            continue;
        }

        size_t columns = tensor.elements / tensor.K;
        if (routed)
        {
            if (profile.expert_count <= 0 ||
                columns % static_cast<size_t>(profile.expert_count) != 0)
            {
                throw std::runtime_error(
                    "Floating routed-expert workspace cannot recover one "
                    "expert projection width from " + tensor.name);
            }
            columns /= static_cast<size_t>(profile.expert_count);
        }

        const bool whole_overlay_expert =
            routed && geometry.apportioned_routed_experts;
        if (!whole_overlay_expert && sharding != nullptr)
        {
            const auto [mode, dimension] = sharding->getModeAndDimension(tensor.name);
            if (isDeepSeekV4AttentionShardDimension(dimension))
                columns = localWorkspaceMatrixShape(tensor, profile, geometry, *sharding, false).output_columns;
            else if (mode == WeightShardingMode::ColumnParallel || mode == WeightShardingMode::RowParallel)
            {
                const size_t shards = static_cast<size_t>(geometry.total_shards);
                columns = (columns + shards - 1) / shards;
            }
        }
        maximum = std::max(maximum, columns);
    }
    return maximum;
}

/**
 * @brief Exact CUDA floating-GEMM pointer and mapped-output workspace.
 *
 * The redirect is an eight-projection graph ABI, not a heuristic reserve. It
 * must use the same cardinality constant as CUDAFloatingPointGemmKernel.
 */
size_t gpuFloatingPointWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,
    size_t execution_rows,
    bool routed_only, LazyWorkspaceSharding &schema)
{
    if (!geometry.device.is_gpu() || profile.architecture == "nemochonk")
        return 0;

    const size_t columns = maximumFloatingProjectionColumns(
        profile, geometry, routed_only, schema);
    if (columns == 0)
        return 0;

    WorkspaceRequirements scoped_gdn;
    if (!routed_only && geometry.planning_policy.gdn_projection_arithmetic != GDNProjectionArithmetic::Native)
    {
        const auto &sharding = schema.get();
        for (const auto &tensor : profile.tensors)
        {
            if (!WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry)) continue;
            if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next &&
                !geometry.paged_serving_state &&
                tensor.layer_index >= 0 &&
                !isRetainedMTPSidecarLayer(tensor, profile, geometry))
                continue;
            const auto arithmetic = PreparedWeightRepresentationContract::effectiveGDNArithmetic(
                workspaceSourceRole(tensor,profile,geometry), tensor.quant_type, tensor.name, profile.architecture,
                geometry.planning_policy.gdn_projection_arithmetic);
            if (arithmetic != GDNProjectionArithmetic::FP16 && arithmetic != GDNProjectionArithmetic::FP32) continue;
            // Explicit operands declare their fixed-K chain bank; half also its A bank.
            const auto operand = arithmetic == GDNProjectionArithmetic::FP16
                ? FloatingActivationOperandPrecision::FP16RNE : FloatingActivationOperandPrecision::FP32;
            const auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, sharding, false);
            if (!shape.valid()) throw std::invalid_argument("GDN explicit-operand workspace has no source matrix geometry: " + tensor.name);
            if (geometry.device.is_rocm())
                scoped_gdn.merge(rocm::floating_gemm_workspace::projectionRequirements(
                    execution_rows, shape.input_columns, operand));
            else
                scoped_gdn.merge(cuda::floating_gemm_workspace::projectionRequirements(
                    execution_rows, shape.output_columns, shape.input_columns, operand));
        }
    }

    // The routed-only ROCm caller already composes the descriptor-based
    // direct/compact GEMM contract. Dense/continuation graphs need its same
    // BLAS region and pointer ABI here, without a second live ledger.
    if (geometry.device.is_rocm())
    {
        if (routed_only) return 0;
        scoped_gdn.merge(rocm::floating_gemm_workspace::projectionRequirements());
        return scoped_gdn.total_bytes_with_alignment();
    }

    // Count both physical pointer triplets: the wrapper and its cuBLAS
    // adapter use distinct captured addresses. Runtime and admission now
    // compose the same names instead of separately reconstructing their sum.
    auto requirements = cuda::floating_gemm_workspace::projectionRequirements(execution_rows, columns);
    requirements.merge(scoped_gdn);
    if (!routed_only && geometry.compact_routed_expert_token_rows)
    {
        const auto routed_columns = maximumFloatingProjectionColumns(profile, geometry, true, schema);
        if (routed_columns > 0)
            requirements.merge(cuda::floating_gemm_workspace::projectionRequirements(
                compactRoutedExpertWorkspaceRows(profile, geometry).second, routed_columns));
    }
    return requirements.total_bytes_with_alignment();
}

/** @brief Whether this participant materializes at least one full-attention layer. */
bool hasFullAttentionLayer(
    const ModelMemoryProfile& profile,
    int first_layer,
    int last_layer)
{
    // Model-owned attention state (DeepSeek-V4) has no full-attention cache
    // layer: no RoPE ABI, attention member or KV conversion consumer exists.
    if (profile.totalLayerCount() > 0 &&
        PersistentStateMemoryEstimator::layerStateKind(
            profile, std::clamp(first_layer, 0, profile.totalLayerCount() - 1)) ==
            LayerStateKind::ModelOwned)
        return false;

    const bool explicit_full_attention = std::any_of(
        profile.tensors.begin(),
        profile.tensors.end(),
        [&](const TensorSizeInfo& tensor)
        {
            return tensor.layer_index >= first_layer &&
                   tensor.layer_index <= last_layer &&
                   tensor.name.ends_with(".attn_q.weight");
        });
    if (explicit_full_attention)
        return true;

    if (profile.full_attention_interval > 0)
    {
        for (int layer = std::max(0, first_layer);
             layer <= last_layer;
             ++layer)
        {
            if ((layer + 1) % profile.full_attention_interval == 0)
                return true;
        }
        return false;
    }

    /* A non-hybrid attention model uses full attention in every layer. */
    const bool model_is_hybrid = hasHybridRecurrentLayer(
        profile,
        0,
        std::max(0, profile.n_layers - 1));
    return !model_is_hybrid && profile.n_heads > 0 && profile.head_dim > 0;
}

/**
 * @brief Describe the independently owned learned MTP attention member.
 * @param profile Complete model metadata, including trailing learned blocks.
 * @param geometry Main participant and retained verifier declaration.
 * @return Exact admitted local/full-head compact geometry, or no member when MTP is not retained.
 *
 * The explicit QFN sidecar policy selects real TP-local or full replicated heads.
 * Its compact query horizon remains separate from shifted-prefill projection
 * capacity; no raw source shape selects a different placement.
 */
std::optional<WorkspaceMemoryGeometry> retainedMTPAttentionGeometry(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (!ownsRetainedPredictor(profile, geometry))
        return std::nullopt;
    const bool replicated=predictorIsReplicated(profile,geometry);
    return WorkspaceMemoryGeometry{
        .device = geometry.device,
        .device_compute_units = geometry.device_compute_units,
        .cpu_execution = geometry.cpu_execution,
        .batch_size = geometry.batch_size,
        .resident_graph_rows = geometry.mtp_target_query_rows,
        .max_context_rows = geometry.max_context_rows,
        .local_d_ff = profile.d_ff,
        .local_query_head_start = replicated ? 0 : geometry.local_query_head_start,
        .local_query_heads = replicated ? profile.n_heads : geometry.local_query_heads,
        .local_kv_head_start = replicated ? 0 : geometry.local_kv_head_start,
        .local_kv_heads = replicated ? profile.n_kv_heads : geometry.local_kv_heads,
        .local_vocab = profile.vocab_size,
        .first_layer = profile.mainLayerCount(),
        .last_layer = profile.totalLayerCount() - 1,
        .total_shards = replicated ? 1 : geometry.total_shards,
        .generation_request_capacity = geometry.generation_request_capacity,
        .attention_kv_format = geometry.attention_kv_format,
        .attention_visibility = geometry.attention_visibility,
        .weight_components = WeightComponentScope::LayersOnly,
    };
}

/**
 * @brief Exact attention descriptors for one concrete participant geometry.
 * @param profile Complete model head dimensions.
 * @param geometry Actual sharded main or replicated compact member.
 * @return Mergeable canonical descriptors with backend-selected partial floors.
 *
 * CUDA declares the current resident prefill graph. ROCm additionally declares
 * its non-monotonic geometry-selected family envelope, exactly as
 * AttentionComputeStage does before publishing the stable arena address. The
 * canonical contract also retains split-decode, device-param, and FP32 K/V
 * conversion buffers so admission and the runtime kernel cannot diverge.
 */
WorkspaceRequirements exactAttentionMemberRequirements(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    // DeepSeek-V4 builds no AttentionComputeStage: its sparse MQA kernel owns
    // arena-declared scratch (DeepSeekV4BufferLayout), so no FA2/split-decode
    // workspace exists to admit.
    if (profile.deepseek_v4)
        return {};
    const bool has_exact_local_query_heads =
        geometry.local_query_heads > 0;
    if (geometry.device_compute_units <= 0 || geometry.batch_size <= 0 ||
        geometry.resident_graph_rows <= 0 || profile.n_heads <= 0 ||
        profile.head_dim <= 0 || geometry.total_shards <= 0 ||
        (!has_exact_local_query_heads &&
         profile.n_heads % geometry.total_shards != 0))
    {
        throw std::runtime_error(
            "Attention workspace planning requires positive graph/device "
            "geometry, physical execution-unit count, and either an exact local query "
            "head assignment or a uniformly divisible model head count");
    }

    const int local_query_heads =
        has_exact_local_query_heads
            ? geometry.local_query_heads
            : profile.n_heads / geometry.total_shards;

    if (geometry.device.is_cpu())
    {
        const attention::AttentionWorkspaceCardinality cardinality =
            attention::planAttentionWorkspaceCardinality(
                geometry.resident_graph_rows,
                geometry.batch_size);
        return attention_workspace::cpuParallelRequirements({
                   .compact_query_rows = cardinality.compact_query_rows,
                   .local_query_heads = local_query_heads,
                   .head_dim = profile.head_dim,
                   .worker_count = geometry.device_compute_units,
               });
    }
    if (!geometry.device.is_gpu())
    {
        throw std::runtime_error(
            "Attention workspace planning requires a CPU, CUDA, or ROCm device");
    }
    if (geometry.max_context_rows <= 0)
    {
        throw std::runtime_error(
            "GPU attention workspace planning requires a positive configured context horizon");
    }

    size_t partial_output = 0;
    size_t partial_m = 0;
    size_t partial_l = 0;

    const int local_kv_heads =
        geometry.local_kv_heads > 0
            ? geometry.local_kv_heads
            : std::max(
                  1,
                  (profile.n_kv_heads + geometry.total_shards - 1) /
                      geometry.total_shards);

    if (geometry.device.is_cuda())
    {
        const cuda::fa2_policy::FA2PrefillParallelGeometry current{
            .batch_size = geometry.batch_size,
            .query_rows = geometry.resident_graph_rows,
            .local_query_heads = local_query_heads,
            .head_dim = profile.head_dim,
            .kv_capacity = geometry.max_context_rows,
            .sm_count = geometry.device_compute_units,
            .requested_axis =
                attention::AttentionPrefillParallelAxis::GeometrySelected,
            .visible_kv_heads = local_kv_heads,
            .head_start = geometry.local_query_head_start,
            .replicated_gqa_n_rep = local_query_heads < profile.n_heads && local_kv_heads == profile.n_kv_heads
                ? profile.n_heads / profile.n_kv_heads : 0,
            .native_kv_format = geometry.attention_kv_format,
            .visibility = geometry.attention_visibility,
            .query_warp_groups_override = geometry.planning_policy.cuda_fa2_q_warp_groups,
            .pv_warps_override = geometry.planning_policy.cuda_fa2_hd256_pv_warps,
            .tile_kv_override = geometry.planning_policy.cuda_fa2_tile_kv,
        };
        const auto plan = cuda::fa2_policy::selectFA2PrefillParallelPlan(current);
        if (!plan.valid)
        {
            throw std::runtime_error(
                "CUDA attention workspace policy rejected admitted graph geometry");
        }
        partial_output = plan.partial_output_bytes;
        partial_m = plan.partial_m_bytes;
        partial_l = plan.partial_l_bytes;

        // Physical admission consumes the same non-monotonic family envelope
        // as AttentionComputeStage, before weights or captures own any bytes.
        // The admitted query-row bound is independent of the full KV horizon:
        // charging unadmitted larger buckets defeats resident-bucket selection.
        const auto family = cuda::fa2_policy::
            selectFA2GeometrySelectedWorkspaceEnvelope(current);
        if (family.usesContextParallelism())
        {
            partial_output = std::max(partial_output, family.partial_output_bytes);
            partial_m = std::max(partial_m, family.partial_m_bytes);
            partial_l = std::max(partial_l, family.partial_l_bytes);
        }
    }
    else if (geometry.device.is_rocm())
    {
        const rocm::fa2_policy::ROCmFA2PrefillParallelGeometry current{
            .batch_size = geometry.batch_size,
            .query_rows = geometry.resident_graph_rows,
            .local_query_heads = local_query_heads,
            .head_dim = profile.head_dim,
            .kv_capacity = geometry.max_context_rows,
            .compute_unit_count = geometry.device_compute_units,
            .lds_capacity_bytes =
                rocm::fa2_policy::kROCmFA2LDSCapacityBytes,
            .requested_axis =
                attention::AttentionPrefillParallelAxis::GeometrySelected,
            .kv_format = geometry.attention_kv_format,
            .visibility = geometry.attention_visibility,
        };
        const auto plan =
            rocm::fa2_policy::selectROCmFA2PrefillParallelPlan(current);
        if (!plan.valid)
        {
            throw std::runtime_error(
                "ROCm attention workspace policy rejected admitted graph geometry");
        }
        partial_output = plan.partial_output_bytes;
        partial_m = plan.partial_m_bytes;
        partial_l = plan.partial_l_bytes;

        // ROCm obeys the same admitted-query/full-context distinction as CUDA.
        const auto family = rocm::fa2_policy::
            selectROCmFA2GeometrySelectedWorkspaceEnvelope(current);
        if (family.valid && family.usesContextParallelism())
        {
            partial_output = std::max(
                partial_output, family.partial_output_bytes);
            partial_m = std::max(partial_m, family.partial_m_bytes);
            partial_l = std::max(partial_l, family.partial_l_bytes);
        }
    }

    const int rocm_replicated_gqa_n_rep =
        (local_query_heads < profile.n_heads &&
         local_kv_heads == profile.n_kv_heads &&
         profile.n_kv_heads > 0)
            ? (profile.n_heads / profile.n_kv_heads)
            : 0;
    const attention::AttentionWorkspaceCardinality cardinality =
        attention::planAttentionWorkspaceCardinality(
            geometry.resident_graph_rows,
            geometry.batch_size);
    return attention_workspace::requirements({
               .compact_query_rows = cardinality.compact_query_rows,
               .request_count = cardinality.request_count,
               .local_query_heads = local_query_heads,
               .local_kv_heads = local_kv_heads,
               .head_dim = profile.head_dim,
               .context_rows = geometry.max_context_rows,
               .decode_splits = geometry.device.is_cuda()
                   ? attention_workspace::cudaGQADecodeSplitCapacity(
                         local_query_heads, local_kv_heads, geometry.max_context_rows)
                   : (geometry.device.is_rocm()
                          ? rocm::fa2_policy::rocmGQADecodeSplitCapacity(
                                local_query_heads,
                                local_kv_heads,
                                geometry.max_context_rows,
                                rocm_replicated_gqa_n_rep)
                          : attention_workspace::kMaximumDecodeSplits),
               .partial_output_floor_bytes = partial_output,
               .partial_m_floor_bytes = partial_m,
               .partial_l_floor_bytes = partial_l,
               // Activation precision is selected after metadata admission.
               // Reserve the union required by the FP32-compatible graph so a
               // later precision choice cannot invalidate physical capacity.
               .include_device_params = true,
               .include_fp32_kv_conversion =
                   geometry.device.is_rocm()
                       ? rocm::fa2_policy::rocmFA2NeedsFP32KVConversion(
                             profile.head_dim,
                             geometry.attention_kv_format,
                             debugEnv().rocm.fa_disable_native_kv)
                       : true,
               .include_split_done_counters = geometry.device.is_rocm(),
           });
}

/**
 * @brief Merge actual main and retained MTP attention by stable workspace name.
 * @param profile Complete main and learned-block metadata.
 * @param geometry Main participant's admitted execution family.
 * @return Bytes in the shared descriptor union, without summing aliases.
 */
size_t exactAttentionWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (profile.architecture == "nemochonk")
        return 0u;
    WorkspaceRequirements requirements;
    // Match QwenGraphBase's typed main-reader selection. QFN .attn_q sources
    // feed selected-index QSA whose scratch belongs to BufferArena, not a
    // generic dense FA2 context-parallel family. Dense predictor ownership is
    // independent and remains in the exact sidecar union below, including PP
    // scopes that contain only that predictor. KV conversion/RoPE are separate.
    const auto main_consumer = profile.flash_next
        ? GraphAttentionConsumer::Selected : GraphAttentionConsumer::Dense;
    if (main_consumer == GraphAttentionConsumer::Dense &&
        hasFullAttentionLayer(profile, geometry.first_layer, geometry.last_layer))
        requirements = exactAttentionMemberRequirements(profile, geometry);
    if (const auto sidecar = retainedMTPAttentionGeometry(profile, geometry))
        requirements.merge(exactAttentionMemberRequirements(profile, *sidecar));
    return requirements.total_bytes_with_alignment();
}

/**
 * @brief Price the two graph-stable KV precision-conversion buffers.
 *
 * GPU KV caches publish one K and one V scratch address for the complete
 * context horizon. Every supported storage precision must be able to expose
 * FP32 rows, so four bytes per logical element is the common upper envelope
 * used by both CUDA and ROCm cache implementations. Multiple main/MTP caches
 * share these stable names and therefore retain the maximum pair once.
 */
size_t exactKVConversionWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (!geometry.device.is_gpu())
        return 0u;
    if (geometry.batch_size <= 0 || geometry.max_context_rows <= 0 ||
        profile.head_dim <= 0 || profile.n_kv_heads <= 0 ||
        geometry.total_shards <= 0)
    {
        throw std::runtime_error(
            "KV workspace planning requires positive batch, context, head, and TP geometry");
    }
    // The model-owned attention banks of DeepSeek-V4 and V4.1 publish no KV
    // precision-conversion scratch; every other model keeps the canonical pair,
    // even when its full-attention evidence is carried by a single layer marker.
    const bool main_converts = !profile.deepseek_v4 && !profile.deepseek_v41;

    const int local_kv_heads =
        geometry.local_kv_heads > 0
            ? geometry.local_kv_heads
            : std::max(
                  1,
                  (profile.n_kv_heads + geometry.total_shards - 1) /
                      geometry.total_shards);
    const size_t local_kv_width = checkedMultiply(
        static_cast<size_t>(local_kv_heads),
        static_cast<size_t>(profile.head_dim),
        "KV conversion local width");
    WorkspaceRequirements requirements;
    if (main_converts)
        requirements = kv_cache_workspace::conversionRequirements({
            .configured_batch_size = geometry.batch_size,
            .configured_context_rows = geometry.max_context_rows,
            .requested_graph_rows = geometry.resident_graph_rows,
            .requested_batch_size = geometry.batch_size,
            .conversion_row_bytes = checkedMultiply(
                local_kv_width,
                sizeof(float),
                "KV conversion FP32 row"),
            .native_row_bytes = 0u,
        });
    if (const auto sidecar = retainedMTPAttentionGeometry(profile, geometry))
    {
        const size_t replicated_width = checkedMultiply(
            static_cast<size_t>(sidecar->local_kv_heads),
            static_cast<size_t>(profile.head_dim), "replicated MTP KV width");
        requirements.merge(kv_cache_workspace::conversionRequirements({
            .configured_batch_size = sidecar->batch_size,
            .configured_context_rows = sidecar->max_context_rows,
            .requested_graph_rows = sidecar->resident_graph_rows,
            .requested_batch_size = sidecar->batch_size,
            .conversion_row_bytes = checkedMultiply(
                replicated_width, sizeof(float), "replicated MTP KV conversion row"),
            .native_row_bytes = 0u,
        }));
    }
    return requirements.total_bytes_with_alignment();
}

/**
 * @brief Price the graph-stable RoPE workspace on GPU and CPU participants.
 *
 * GPU RoPE owns one row-varying position buffer, an initialize-once bank of
 * inverse frequencies, and a device-owned replay parameter; the same contract
 * is returned by every CUDA/ROCm precision specialization. CPU RoPE owns one
 * shared set of angle planes for the largest graph invocation's rows at the
 * effective rotated width, priced by the same function the kernel declares.
 */
size_t exactRoPEWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (profile.architecture == "nemochonk")
        return 0u;
    if (!hasFullAttentionLayer(
            profile, geometry.first_layer, geometry.last_layer))
    {
        return 0u;
    }
    if (geometry.device.is_cpu())
    {
        // Prefill rows are batch x bucket; grouped verifier graphs rotate their
        // own target rows. The serial graph family shares one maximum extent.
        const size_t prefill_rows = checkedMultiply(
            static_cast<size_t>(std::max(1, geometry.batch_size)),
            static_cast<size_t>(std::max(1, geometry.resident_graph_rows)),
            "CPU RoPE angle rows");
        const int rows = checkedWorkspaceDimension(
            std::max(prefill_rows, static_cast<size_t>(std::max(0, geometry.mtp_target_query_rows))),
            "CPU RoPE angle rows");
        return cpu_rope_workspace::requirements({
                   .graph_rows = rows,
                   .rotary_dim = profile.effectiveRotaryDimension(),
               })
            .total_bytes_with_alignment();
    }
    if (!geometry.device.is_gpu() || profile.architecture == "nemochonk")
        return 0u;
    return rope_workspace::requirements({
               .graph_rows = geometry.resident_graph_rows,
           })
        .total_bytes_with_alignment();
}

/**
 * @brief Price the graph-stable token-ID publication on its embedding owner.
 *
 * Pipeline followers do not build an embedding stage. Every participant that
 * does build one, including each vocabulary-parallel TP shard, publishes the
 * same retained row capacity through the backend-neutral embedding contract.
 */
size_t exactEmbeddingWorkspaceBytes(
    const WorkspaceMemoryGeometry& geometry)
{
    if (!geometry.device.is_gpu() || !geometry.owns_embedding)
        return 0u;
    return embedding_workspace::requirements({
               .graph_rows = geometry.resident_graph_rows,
           })
        .total_bytes_with_alignment();
}

} // namespace

size_t WorkspaceMemoryEstimator::estimate(
    int batch_size,
    int max_seq_len,
    int d_model,
    int d_ff,
    int vocab_size,
    DeviceId device)
{
    // CPU kernels don't use a GPU workspace manager
    if (device.is_cpu())
    {
        return 0;
    }

    if (batch_size <= 0 || d_model <= 0 || vocab_size <= 0)
    {
        return 0;
    }
    size_t B = static_cast<size_t>(batch_size);
    size_t S = static_cast<size_t>(max_seq_len);
    size_t D = static_cast<size_t>(d_model);
    size_t F = static_cast<size_t>(d_ff);
    size_t V = static_cast<size_t>(vocab_size);

    constexpr size_t FP32 = 4;

    // Terminal-row LM head and padded-N library workspace.
    size_t lm_head_workspace = 3 * B * V * FP32;
    size_t padded_n = 8 * V * FP32;

    /*
     * The grouped-prefill NativeQuantised path owns four row-scaled workspaces for
     * the largest FFN projection: Q8 input (1 byte/value), one INT32
     * accumulator, three concurrent INT32 accumulator slots, and one FP32
     * temporary output. Together these are 21 bytes per output element.
     */
    size_t grouped_prefill = 21 * B * S * F;

    // Blockwise Q8 scales and sums: two FP32 values per 32-value K block.
    const size_t max_k = std::max(D, F);
    size_t blockwise_metadata =
        2 * FP32 * B * S * ((max_k + 31) / 32);

    /*
     * Decode K-partition partials, vendor-library descriptors, attention
     * conversion scratch, and other row-independent graph-family consumers.
     * The 320 MiB reserve is measured from the allocator BOM and remains
     * independent of prompt bucket rows.
     */
    constexpr size_t FIXED_GRAPH_FAMILY =
        320ULL * 1024ULL * 1024ULL;

    // Prepared embedding runs never reserve a vocab-by-hidden staging table.
    size_t raw =
        lm_head_workspace +
        padded_n +
        grouped_prefill +
        blockwise_metadata +
        FIXED_GRAPH_FAMILY;

    return std::max(kMinimumGpuGraphFamilyBytes, raw);
}

bool WorkspaceMemoryEstimator::ownsProjectionSource(const TensorSizeInfo &tensor,
    const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry)
{
    // A malformed scope must fail even when the first tensor is layer-local.
    (void)weightScopeOwnsEmbedding(geometry.weight_components);
    (void)weightScopeOwnsTerminal(geometry.weight_components);
    return workspaceOwnsTensorImpl(tensor, profile, geometry);
}

bool WorkspaceMemoryEstimator::ownsGenericCUDAQuantizedProjectionSource(
    const TensorSizeInfo &tensor, const ModelMemoryProfile &profile,
    const WorkspaceMemoryGeometry &geometry)
{
    return ownsProjectionSource(tensor, profile, geometry) &&
        workspaceSourceRole(tensor, profile, geometry) != WeightRole::Embedding &&
        isQuantizedMatrixWeight(tensor) &&
        // The grids of a V4.1 card read every layer matrix with scratch of the arena. Only the vocabulary head is a separate product.
        (!profile.deepseek_v41 || !geometry.device.is_gpu() || isTerminalProjectionWeight(tensor.name)) &&
        (geometry.routed_projection_workspace !=
            RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard ||
            !isRoutedExpertWeight(tensor.name));
}

size_t WorkspaceMemoryEstimator::genericCUDAQuantizedProjectionBytes(
    const ModelMemoryProfile &profile, const WorkspaceMemoryGeometry &geometry)
{
    LazyWorkspaceSharding schema(profile);
    return exactCUDAQuantizedGemmWorkspaceBytes(profile, geometry, schema);
}

size_t WorkspaceMemoryEstimator::estimate(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    const bool native_routed_projection_owner = geometry.routed_projection_workspace ==
        RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard;
    if (native_routed_projection_owner &&
        (!profile.deepseek_v4 || !geometry.device.is_cuda() || geometry.total_shards < 2 ||
         !geometry.runtime_device_policy_available || geometry.mtp_target_query_rows != 0))
        throw std::invalid_argument("Native DeepSeek-V4 routed projection quote requires its admitted ordinary CUDA shard");
    if(geometry.source_tensor_index)geometry.source_tensor_index->requireProfile(profile);
    if (geometry.gpu_gdn_retention &&
        (!geometry.device.is_gpu() || geometry.mtp_target_query_rows <= 0))
        throw std::invalid_argument("Explicit retained GDN workspace requires a GPU verifier envelope");
    // Validate the selected source contract before adding any BOM contributions,
    // including floating selected weights that ordinary quantized loops do not visit.
    (void)Qwen4ExpProjectionWorkspace::selected(geometry.qfn_hc_up_activation, geometry.qfn_gdn_output_activation,
        profile.flash_next.has_value(),WeightRole::Other,{}, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile);
    // All selected tensors share one source schema. Keep construction lazy so
    // an empty correction scope neither resolves a factory nor changes errors.
    LazyWorkspaceSharding schema(profile);
    for(const auto &tensor:profile.tensors)
    {
        if(!WorkspaceMemoryEstimator::ownsProjectionSource(tensor,profile,geometry)||
            !Qwen4ExpProjectionWorkspace::selected(geometry.qfn_hc_up_activation, geometry.qfn_gdn_output_activation,
                profile.flash_next.has_value(),workspaceSourceRole(tensor,profile,geometry),tensor.name, geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile))continue;
        if(!tensor.K||tensor.elements%tensor.K)
            throw std::invalid_argument("QFN correction workspace requires an exact native matrix extent");
        const auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, schema.get(),
            geometry.mtp_terminal_logits_layout == MTPTerminalLogitsLayout::FullVocabularyPerParticipant);
        const WeightSliceSpec prepared_slice{
            .source_rows = tensor.elements / tensor.K, .source_cols = tensor.K,
            .row_count = static_cast<std::size_t>(shape.output_columns),
            .col_count = static_cast<std::size_t>(shape.input_columns)};
        Qwen4ExpProjectionWorkspace::validateGDNOutputInvocation(
            geometry.qfn_gdn_output_activation, profile.flash_next.has_value(),
            workspaceSourceRole(tensor,profile,geometry), tensor.name, geometry.batch_size, prepared_slice);
        Qwen4ExpProjectionWorkspace::validateFAOutputInvocation(
            geometry.qfn_fa_output_activation, profile.flash_next.has_value(),
            workspaceSourceRole(tensor,profile,geometry), tensor.name, profile.mainLayerCount(),
            geometry.batch_size, prepared_slice);
        Qwen4ExpProjectionWorkspace::validateGDNQKVProfileInvocation(
            geometry.qfn_gdn_qkv_activation, profile.flash_next.has_value(),
            workspaceSourceRole(tensor,profile,geometry), tensor.name, &profile,
            geometry.batch_size, prepared_slice);
        // Correction consumes the unchanged original Q8 decoder on both GDN
        // projection boundaries. A floating derivative is a different typed
        // implementation and must reject before admitting residual banks.
        if ((Qwen4ExpProjectionWorkspace::gdnQKVProfilePrecision(geometry.qfn_gdn_qkv_activation,
                 profile.flash_next.has_value(), workspaceSourceRole(tensor,profile,geometry), tensor.name, &profile) ==
                 QuantizedActivationOperandPrecision::TwoTermQ8 ||
             Qwen4ExpProjectionWorkspace::gdnOutputPrecision(geometry.qfn_gdn_output_activation,
                 profile.flash_next.has_value(), workspaceSourceRole(tensor,profile,geometry), tensor.name) ==
                 QuantizedActivationOperandPrecision::TwoTermQ8) &&
            PreparedWeightRepresentationContract::resolve(workspaceSourceRole(tensor,profile,geometry), tensor.quant_type,
                tensor.name, profile.architecture, geometry.planning_policy.gdn_projection_arithmetic,
                geometry.planning_policy.moe_router_arithmetic) != ModelPreparedWeightRepresentation::SourceNative)
            throw std::invalid_argument("QFN GDN correction requires its unchanged original source-native representation: tensor=" +
                tensor.name + " requested_gdn_arithmetic=" +
                std::string(gdnProjectionArithmeticName(geometry.planning_policy.gdn_projection_arithmetic)));
        if (Qwen4ExpProjectionWorkspace::faOutputPrecision(geometry.qfn_fa_output_activation,
                profile.flash_next.has_value(), workspaceSourceRole(tensor,profile,geometry), tensor.name,
                profile.mainLayerCount()) == QuantizedActivationOperandPrecision::TwoTermQ8 &&
            (tensor.elements / tensor.K != static_cast<std::size_t>(profile.d_model) ||
             tensor.K != checkedMultiply(static_cast<std::size_t>(profile.n_heads),
                 static_cast<std::size_t>(profile.head_dim), "QFN FA original global-query width")))
            throw std::invalid_argument("QFN FA-output admission requires the original global-query output matrix");
        (void)Qwen4ExpProjectionWorkspace::requirements(geometry.device,geometry.qfn_hc_up_activation,geometry.qfn_gdn_output_activation,true,
            workspaceSourceRole(tensor,profile,geometry),tensor.name,tensor.quant_type,1,
            checkedWorkspaceDimension(tensor.elements/tensor.K,"QFN correction native output"),
            checkedWorkspaceDimension(tensor.K,"QFN correction native input"), geometry.qfn_fa_output_activation, profile.mainLayerCount(), geometry.qfn_gdn_qkv_activation, &profile);
    }
    // Verifier-only PP followers retain main-layer rollback state without
    // constructing or validating a terminal predictor graph.
    (void)weightScopeOwnsEmbedding(geometry.weight_components);
    (void)weightScopeOwnsTerminal(geometry.weight_components);
    if (profile.flash_next && ownsRetainedPredictor(profile,geometry))
        (void)predictorIsReplicated(profile,geometry);
    const size_t legacy_dense_baseline_bytes = estimate(
        geometry.batch_size,
        geometry.resident_graph_rows,
        profile.d_model,
        geometry.local_d_ff,
        profile.vocab_size,
        geometry.device);
    /*
     * ROCm quantized graphs can be dominated by the compact LM-head split-K
     * arena rather than prompt-row scratch.  Use the same stable-name factory
     * as the production kernel and retain the larger complete dense envelope;
     * the historical floor remains only for non-GEMM graph primitives that do
     * not yet expose typed metadata-only contracts.
     */
    const size_t cuda_quantized_gemm_bytes =
        exactCUDAQuantizedGemmWorkspaceBytes(profile, geometry, schema);
    const size_t rocm_quantized_gemm_bytes =
        exactROCmQuantizedGemmWorkspaceBytes(profile, geometry, schema);
    /*
     * A complete ROCm quantized matrix inventory supplies the real stable-name
     * GEMM contract. The historical 800 MiB blanket predates that inventory
     * and overlaps the exact MoE, attention, and GEMM names added below; using
     * both creates a second physical ledger. Profiles without such an
     * inventory retain the legacy conservative envelope until their backend
     * exposes equivalent metadata-only contracts.
     */
    const size_t exact_quantized_gemm_bytes = std::max(
        cuda_quantized_gemm_bytes, rocm_quantized_gemm_bytes);
    // A native shard can have an exact empty generic projection family.
    // Do not reinterpret that declaration as missing device/source geometry.
    const size_t dense_baseline_bytes =
        exact_quantized_gemm_bytes > 0u || native_routed_projection_owner || (profile.deepseek_v41 && geometry.device.is_gpu())
            ? 0u
            : legacy_dense_baseline_bytes;
    size_t bytes = std::max(
        dense_baseline_bytes, exact_quantized_gemm_bytes);
    bytes = checkedAdd(bytes, metadataCUDAQFNResidualWorkspaceBytes(profile, geometry, schema),
        "metadata-only CUDA QFN residual activation requirements");
    auto moe_workspace = geometry.device.is_gpu() && !profile.deepseek_v41
        ? exactMoEWorkspaceRequirements(profile, geometry)
        : WorkspaceRequirements{};
#ifdef HAVE_CUDA
    // One typed launch-scratch region collects every chunk-local prefill plane
    // below; the region-aware total overlays them on the existing MoE gate
    // anchor (rule 15, proven disjoint [write,last-read] intervals, one stream).
    WorkspaceRequirements dsv4_launch_scratch;
    const bool denseCUDA = profile.deepseek_v4 && geometry.device.is_cuda() &&
        geometry.total_shards > 1 && geometry.resident_graph_rows > 0;
    // The automatic planner runs on discovery root. A selected rank's CUDA
    // ordinal must never index the root's process-local hardware publication.
    auto hardware = geometry.observed_cuda;
    if (denseCUDA && hardware) hardware->require(geometry.device);
    if (denseCUDA && !hardware && geometry.runtime_device_policy_available &&
        (profile.deepseek_v4->csa_layers || deepseek4::kDeepSeekV4HopperSplitCompiled))
    {
        const auto &local = cudaHardwareMetadata().at(geometry.device.ordinal);
        hardware = ObservedCUDAArchitecture{geometry.device, local.sm_major, local.sm_minor, local.sm_count};
    }
    if (denseCUDA && profile.deepseek_v4->csa_layers)
    {
        // Both scorer modes use the same persistent layout; only CTA-local scratch differs.
        (void)deepseek4::resolveCountedIndexerArithmetic(
            deepseek4::prefillIndexerArithmetic(geometry.deepseek_v4_resolved_routed_prefill_arithmetic),
            true, deepseek4::kDeepSeekV4HopperSplitCompiled,
            hardware.has_value(), hardware ? hardware->sm_major : 0, hardware ? hardware->sm_minor : 0);
    }
    const auto dsv4AliasedPlane = [](WorkspaceDescriptor descriptor) {
        descriptor.alias_with = deepseek4::prefillLaunchScratchAliases();
        return descriptor;
    };
    if (deepseek4::kDeepSeekV4HopperSplitCompiled && denseCUDA && geometry.first_layer <= geometry.last_layer)
    {
        // Without runtime hardware facts, quote for possible Hopper TP.
        // Whole-projection Wo and builds without the objects have no bank.
        const auto outputMember = [&] {
            if (!hardware) return deepseek4::DeepSeekV4PrefillMember::CountedHopperSplitOutput;
            return deepseek4::deepSeekV4OutputArithmetic(true, deepseek4::PrefillWoPlacement::LocalTensorParallel,
                hardware->sm_major, hardware->sm_minor);
        }();
        if (outputMember == deepseek4::DeepSeekV4PrefillMember::CountedHopperSplitOutput)
        {
            const auto &m = *profile.deepseek_v4;
            const auto shards = DeepSeekV4TensorParallelGeometry::partition(m, geometry.total_shards);
            const auto &local = shards.shard(geometry.shard_index);
            const auto groupWidth = checkedMultiply(m.heads / m.o_groups, m.head_dim, "DeepSeek-V4 wo_a K");
            const auto fullWidth = checkedMultiply(local.group_count, m.o_rank, "DeepSeek-V4 wo_b K");
            const auto rows = checkedMultiply(geometry.batch_size, geometry.resident_graph_rows, "DeepSeek-V4 Wo rows");
            const auto split = deepseek4::prefillOutputSplitBytes(
                checkedWorkspaceDimension(rows, "DeepSeek-V4 Wo rows"), local.group_count,
                checkedWorkspaceDimension(groupWidth, "DeepSeek-V4 wo_a K"),
                checkedWorkspaceDimension(fullWidth, "DeepSeek-V4 wo_b K"));
            std::unordered_map<std::string_view, const TensorSizeInfo *> sourceTensors;
            sourceTensors.reserve(profile.tensors.size());
            for (const auto &t : profile.tensors) sourceTensors.emplace(t.name,&t);
            const auto layerWeights = [&](int layer) {
                const auto prefix="blk."+std::to_string(layer)+".";
                return loadDeepSeekV4LayerWeights([&](const std::string &name) -> const TensorSizeInfo * {
                    const auto it=sourceTensors.find(prefix+name);
                    return it==sourceTensors.end() ? nullptr : it->second;
                });
            };
            const auto sourceType = [](const TensorSizeInfo *t) {
                const auto type=t ? tensorTypeFromName(t->quant_type) : std::nullopt;
                if (!type) throw std::invalid_argument("DeepSeek-V4 Hopper workspace quote lacks a known original projection source");
                return *type;
            };
            bool hasSplitWo=false;
            for (int layer=geometry.first_layer;layer<=geometry.last_layer;++layer)
            {
                const auto w=layerWeights(layer);
                const bool splitWo=deepseek4::usesOutputSplitBank(sourceType(w.output_a), sourceType(w.output_b), outputMember);
                hasSplitWo |= splitWo;
            }
            if (hasSplitWo) dsv4_launch_scratch.buffers.push_back(dsv4AliasedPlane({deepseek4::kPrefillOutputSplitBank, split,
                deepseek4::kSplitOutputAlignment, true}));
            // Only the router's normalized-hidden plane is new; shared Down
            // continues with the original workspace and arithmetic.
            const auto post = deepseek4::countedPrefillPostRoundedBytes(
                checkedWorkspaceDimension(rows, "DeepSeek-V4 post rows"), m.hidden);
            dsv4_launch_scratch.buffers.push_back(dsv4AliasedPlane({deepseek4::kPrefillPostRoundedBank, post,
                deepseek4::kPrefillPostRoundedAlignment, true, WorkspaceExecutionRegime::PrefillOnly}));
            // Packed grouped post reuses two distinct allocations: the
            // activation retires before compact Down writes Gate, while
            // middle shares the otherwise idle floating Up plane.
            if (deepseek4::requiresGroupedRoutedPrefillWorkspace(geometry.deepseek_v4_resolved_routed_prefill_arithmetic))
            {
                const auto postRows = checkedWorkspaceDimension(rows, "DeepSeek-V4 grouped post rows");
                if (geometry.deepseek_v4_grouped_routed_intermediate <= 0)
                    throw std::invalid_argument("DeepSeek-V4 grouped post quote requires an admitted local routed interval");
                const auto localF = checkedWorkspaceDimension(geometry.deepseek_v4_grouped_routed_intermediate,
                    "DeepSeek-V4 grouped post local routed interval");
                for (auto descriptor : {WorkspaceDescriptor{deepseek4::kPrefillRoutedActivationBank,
                        deepseek4::countedPrefillRoutedBytes(postRows, m.experts_used, unsigned(m.hidden)),
                        deepseek4::kPrefillPostRoundedAlignment, true, WorkspaceExecutionRegime::PrefillOnly},
                    WorkspaceDescriptor{deepseek4::kPrefillRoutedMiddleBank,
                        deepseek4::countedPrefillRoutedBytes(postRows, m.experts_used, localF),
                        deepseek4::kPrefillPostRoundedAlignment, true, WorkspaceExecutionRegime::PrefillOnly}})
                {
                    deepseek4::describeGroupedPostScratchLifetime(descriptor);
                    dsv4_launch_scratch.buffers.push_back(std::move(descriptor));
                }
            }
            const auto denseIngress = [&] {
                return !hardware || deepseek4::deepSeekV4SplitIngressSelected(
                    deepseek4::deepSeekV4QueryPrefillPolicy(deepseek4::PostAttentionBoundary::LocalIntermediateShard),
                    hardware->sm_major, hardware->sm_minor);
            }();
            if (denseIngress)
            {
                const auto trunk = checkedMultiply(m.hc, m.hidden, "DeepSeek-V4 ingress trunk K");
                const auto mixer = checkedMultiply(m.hc, 2u + m.hc, "DeepSeek-V4 ingress HC N");
                std::size_t ingressBytes=0;
                for (int layer=geometry.first_layer;layer<=geometry.last_layer;++layer)
                {
                    const auto w=layerWeights(layer);
                    // The original model metadata already authenticates the exact
                    // compression schedule; here presence selects its typed wave roster.
                    const auto ratio=w.indexer_q_b ? 4 : w.compressor.kv ? 128 : 0;
                    deepseek4::HopperIngressPlan::Formats formats{};
                    visitDeepSeekV4HopperIngressSources(w,ratio,[&](deepseek4::HopperIngressRole role,const TensorSizeInfo *t) {
                        formats[static_cast<std::size_t>(role)] = deepseek4::hopperIngressSourceEncoding(sourceType(t));
                    });
                    const auto planned = deepseek4::HopperIngressPlan::resolve(formats).workspace(
                        checkedWorkspaceDimension(rows, "DeepSeek-V4 ingress rows"),
                        checkedWorkspaceDimension(trunk, "DeepSeek-V4 ingress trunk K"), m.hidden, m.q_rank,
                        checkedWorkspaceDimension(mixer, "DeepSeek-V4 ingress HC N"),
                        w.indexer_q_b ? checkedWorkspaceDimension((static_cast<std::size_t>(std::max(1, geometry.max_context_rows)) + 3u) / 4u,
                            "DeepSeek-V4 index pool rows") : 0);
                    ingressBytes=std::max(ingressBytes,planned.bytes());
                }
                dsv4_launch_scratch.buffers.push_back(dsv4AliasedPlane({deepseek4::kPrefillIngressSplitBank, ingressBytes,
                    deepseek4::kIngressSplitAlignment, true, WorkspaceExecutionRegime::PrefillOnly}));
            }
        }
        const auto &m = *profile.deepseek_v4;
        if (!hardware || deepseek4::reservesDecodeFlowBanks(hardware->sm_major, hardware->sm_minor))
        {
            // Persistent banks of the two decode dataflow kernels, one each for all layers. Which layers use them depends on shard, SM count and
            // codebooks. Both are charged for every Hopper participant; together they take less than 256 KB.
            for (auto &bank : deepseek4::decodeFlowBanks()) dsv4_launch_scratch.buffers.push_back(std::move(bank));
        }
        // Dense CUDA TP owns a full-depth layer roster. One required bank
        // has the maximum original compressed pool size across serial layers.
        if (geometry.total_shards > 1 && deepseek4::cuda::prefillDecodedKVCompiled())
        {
            const int ratio = m.csa_layers ? 4 : m.hca_layers ? 128 : 0; // Window layers alone need no pool rows.
            if (!hardware || deepseek4::deepSeekV4CountedHopperFixedKSelected(hardware->sm_major, hardware->sm_minor))
            {
                const auto context = static_cast<std::size_t>(std::max(1, geometry.max_context_rows));
                const auto pool = ratio ? checkedWorkspaceDimension((context + ratio - 1) / ratio, "DeepSeek-V4 decoded KV pool rows") : 0;
                const auto rows = checkedMultiply(geometry.batch_size, geometry.resident_graph_rows, "DeepSeek-V4 decoded KV chunk rows");
                const deepseek4::PrefillDecodedKVLayout layout(m.head_dim, pool, m.window,
                    checkedWorkspaceDimension(rows, "DeepSeek-V4 decoded KV chunk rows"));
                dsv4_launch_scratch.buffers.push_back(dsv4AliasedPlane(deepseek4::prefillDecodedKVDescriptor(layout)));
            }
        }
    }
    if (!dsv4_launch_scratch.buffers.empty())
    {
        // The common addition below charges the whole merged envelope once.
        if (const auto *middle = dsv4_launch_scratch.find(deepseek4::kPrefillRoutedMiddleBank))
        {
            const auto *up = moe_workspace.find(MoEWorkspaceBuffers::PREFILL_UP);
            if (!up || up->size_bytes < middle->size_bytes)
                throw std::logic_error("DeepSeek-V4 grouped BF16 middle requires its admitted canonical Up plane");
        }
        for (auto &descriptor : moe_workspace.buffers)
            if (descriptor.name == deepseek4::kPrefillGateAnchor)
                descriptor.alias_with = deepseek4::prefillLaunchScratchAliases();
        moe_workspace.merge(dsv4_launch_scratch);
    }
#endif
    bytes = checkedAdd(bytes, exactCPUProjectionWorkspaceBytes(profile, geometry, schema),
        "CPU invocation-owned projection requirements");
    if (geometry.device.is_cpu())
        bytes = checkedAdd(bytes, cpuTerminalWorkspaceBytes(profile, geometry, schema), "CPU output stage requirements");

    const size_t moe_bytes = moe_workspace.total_bytes_with_alignment();
    bytes = checkedAdd(bytes, moe_bytes, "MoE graph-family and launch-scratch requirements");

    size_t gdn_handoff_bytes = 0u;
    if (geometry.gdn_live_state_handoff)
    {
        const int last_gdn_layer = geometry.last_layer >= 0
            ? geometry.last_layer : profile.mainLayerCount() - 1;
        WorkspaceRequirements handoff;
        std::set<int> layers;
        for (const auto &tensor : profile.tensors)
            if (tensor.name.ends_with(".ssm_out.weight") &&
                tensor.layer_index >= geometry.first_layer &&
                tensor.layer_index <= last_gdn_layer &&
                tensor.layer_index < profile.mainLayerCount())
                layers.insert(tensor.layer_index);
        for (const int layer : layers)
            handoff.merge(gdn_live_state_workspace::requirements(layer, *geometry.gdn_live_state_handoff));
        // Original stage names are disjoint from ordinary GEMM/attention and
        // the separate recurrent_live_state owner. Each prefill graph contains
        // all these layer-local consumers; retain their exact named union once.
        gdn_handoff_bytes = handoff.total_bytes_with_alignment();
        bytes = checkedAdd(bytes, gdn_handoff_bytes, "GDN phase handoff workspace");
    }

    const size_t attention_bytes =
        exactAttentionWorkspaceBytes(profile, geometry);
    bytes = checkedAdd(
        bytes,
        attention_bytes,
        "attention context-summary requirements");

    const size_t kv_conversion_bytes =
        exactKVConversionWorkspaceBytes(profile, geometry);
    bytes = checkedAdd(
        bytes,
        kv_conversion_bytes,
        "KV precision-conversion requirements");

    const size_t rope_bytes = ropeWorkspaceBytes(profile, geometry);
    bytes = checkedAdd(
        bytes,
        rope_bytes,
        "RoPE graph-stable publication requirements");

    const size_t embedding_bytes = exactEmbeddingWorkspaceBytes(geometry);
    bytes = checkedAdd(
        bytes,
        embedding_bytes,
        "embedding token publication requirements");

    const size_t execution_rows = checkedMultiply(
        static_cast<size_t>(std::max(1, geometry.batch_size)),
        static_cast<size_t>(std::max(1, geometry.resident_graph_rows)),
        "floating projection execution rows");
    const size_t floating_projection_bytes =
        gpuFloatingPointWorkspaceBytes(
            profile, geometry, execution_rows, /*routed_only=*/false, schema);
    bytes = checkedAdd(
        bytes,
        floating_projection_bytes,
        "GPU floating projection requirements");


    size_t hybrid_row_scratch_bytes = 0u;
    if (geometry.device.is_gpu() &&
        !(((geometry.cuda_qfn_persistent_megakernels && !geometry.paged_serving_state) ||
           geometry.rocm_qfn_persistent_megakernels) && profile.flash_next) &&
        hasHybridRecurrentLayer(
            profile, geometry.first_layer, geometry.last_layer))
    {
        const size_t gdn_qkv = shardColumns(
            projectionOutputRows(
                profile,
                ".attn_qkv.weight",
                geometry.first_layer,
                geometry.last_layer),
            geometry.total_shards);
        const size_t gdn_gate = shardColumns(
            projectionOutputRows(
                profile,
                ".attn_gate.weight",
                geometry.first_layer,
                geometry.last_layer),
            geometry.total_shards);
        if (gdn_qkv != 0 || gdn_gate != 0)
        {
            /*
             * Hybrid GDN layers add one in-place short-convolution scratch
             * row of QKV width and one three-way deinterleave scratch row of
             * gate width. On ROCm the deinterleave buffer also holds the planes
             * of the chunkwise parallel recurrence when a graph has one request
             * (GDNRecurrenceStage::deinterleaveScratchFloats).
             */
            const size_t hybrid_row_bytes =
                (gdn_qkv + 3 * gdn_gate) * sizeof(float);
            hybrid_row_scratch_bytes =
                checkedMultiply(execution_rows, hybrid_row_bytes,
                                "hybrid recurrent row scratch");
            if (geometry.device.is_rocm() && profile.gdn_state_size > 0)
            {
                const int rows = std::max(1, geometry.resident_graph_rows);
                const size_t planes = 3 * gdn_gate;
                const size_t one_request = checkedAdd(
                    checkedMultiply(static_cast<size_t>(rows), planes, "recurrent planes of one request"),
                    gdn::gdnWYPrefillWorkspaceFloats(rows,
                        checkedWorkspaceDimension(gdn_gate / static_cast<size_t>(profile.gdn_state_size), "recurrent value heads"),
                        profile.gdn_state_size, profile.gdn_state_size),
                    "parallel recurrence of one request");
                const size_t all_requests = checkedMultiply(execution_rows, planes, "recurrent planes of all requests");
                if (one_request > all_requests)
                    hybrid_row_scratch_bytes = checkedAdd(hybrid_row_scratch_bytes,
                        checkedMultiply(one_request - all_requests, sizeof(float), "parallel recurrence bytes"),
                        "hybrid recurrent row scratch");
            }
            bytes = checkedAdd(
                bytes,
                hybrid_row_scratch_bytes,
                "hybrid recurrent scratch");
        }
    }

    // Account for LMHeadStage's SerialGraphFamily argmax-completion counter
    // (LMHeadStage.cpp:1254-1262) whenever this participant owns a terminal
    // vocabulary projection (quantized or floating). Production GPU arena
    // logits are device-resident (never mapped), so ROCM_FP32_MAPPED_REDIRECT
    // is not charged here.
    if (geometry.device.is_gpu() && weightScopeOwnsTerminal(geometry.weight_components))
    {
        const bool has_terminal_projection = std::any_of(
            profile.tensors.begin(), profile.tensors.end(),
            [&](const TensorSizeInfo& tensor) {
                return WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry) &&
                       (isTerminalProjectionWeight(tensor.name) ||
                        workspaceSourceRole(tensor, profile, geometry) == WeightRole::Embedding);
            });
        if (has_terminal_projection)
        {
            WorkspaceRequirements lm_head_control;
            lm_head_control.buffers.emplace_back(
                GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION,
                sizeof(std::uint32_t),
                256,
                true,
                WorkspaceExecutionRegime::Any,
                WorkspaceContentLifetime::SerialGraphFamily);
            // Reserve rounded-up 256B alignment headroom matching linear arena packing.
            const size_t aligned_lm_head_bytes =
                (lm_head_control.total_bytes_with_alignment() + 255u) & ~size_t{255u};
            bytes = checkedAdd(
                bytes, aligned_lm_head_bytes, "LMHead argmax-completion control workspace");
        }
    }

    // Account for TPAllreduceStage's canonical rank-order bank workspace on
    // NemoChonk multi-GPU TP participants (fused [d_model | d_latent] AllReduce).
    if (profile.architecture == "nemochonk" && geometry.device.is_gpu() &&
        geometry.total_shards > 1)
    {
        size_t latent_width = 0u;
        for (const auto& tensor : profile.tensors)
        {
            if (tensor.name.ends_with(".ffn_latent_down.weight") &&
                tensor.K > 0 && tensor.elements >= tensor.K)
            {
                latent_width = std::max(latent_width, tensor.elements / tensor.K);
            }
        }
        const size_t fused_width = checkedAdd(
            static_cast<size_t>(std::max(1, profile.d_model)),
            latent_width,
            "NemoChonk fused AllReduce row width");
        const size_t decode_rows = static_cast<size_t>(
            std::max({1, geometry.batch_size, geometry.mtp_target_query_rows}));
        const size_t raw_rank_bytes = checkedMultiply(
            checkedMultiply(static_cast<size_t>(geometry.total_shards), decode_rows,
                            "NemoChonk TP canonical rank rows"),
            checkedMultiply(fused_width, sizeof(float),
                            "NemoChonk TP canonical rank row bytes"),
            "NemoChonk TP canonical rank-order AllReduce bytes");
        const size_t canonical_rank_bytes = (raw_rank_bytes + 255u) & ~size_t{255u};
        bytes = checkedAdd(
            bytes, canonical_rank_bytes, "NemoChonk TP canonical rank-order AllReduce workspace");
    }

    // Terminal storage follows authored ordinary output demand and the existing
    // retained verifier union. Resident rows bound demand; they never imply it.
    // This named scratch is disjoint from the projection's live output bank.
    size_t vocab_gather_bytes = 0u;
    if (geometry.mtp_terminal_logits_collective ==
        MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather)
    {
        vocab_gather_bytes = VocabularyGatherWorkspaceContract::requirements(
            std::max(geometry.ordinary_terminal_projection.resolveForSequence(
                geometry.batch_size, geometry.resident_graph_rows), geometry.mtp_target_query_rows), profile.vocab_size)
                .total_bytes_with_alignment();
        bytes = checkedAdd(bytes, vocab_gather_bytes, "native terminal vocabulary transpose");
    }

    size_t compact_family_bytes = 0u;
    size_t persistent_hybrid_snapshot_bytes = 0u;
    if (geometry.mtp_target_query_rows > 0)
    {
        /*
         * The exact runtime interval planner can alias many scratch names
         * across the main and compact MTP participants, but it must retain
         * different namespaces and initialize-once publications together.
         * Before graph construction, two independently complete envelopes are
         * therefore the safe compositional bound. Clear the MTP dimension on
         * the recursive call so the compact envelope is added exactly once.
         */
        WorkspaceMemoryGeometry mtp_geometry = geometry;
        mtp_geometry.resident_graph_rows =
            std::max(1, geometry.mtp_target_query_rows);
        mtp_geometry.mtp_target_query_rows = 0;
        // This recursive call prices only transient compact-family scratch.
        // Its retained GDN payload is contributed once by the parent below.
        mtp_geometry.gpu_gdn_retention.reset();
        // The shared main-prefill handoff was already priced above.
        mtp_geometry.gdn_live_state_handoff.reset();
        compact_family_bytes = estimate(profile, mtp_geometry);
        persistent_hybrid_snapshot_bytes = geometry.seat_recurrent_state
            ? 0u : exactHybridVerifierStateWorkspaceBytes(profile, geometry);
        // The bodies of a serving window run one after another as well.
        if (persistent_hybrid_snapshot_bytes > 0 || geometry.seat_recurrent_state)
        {
            /*
             * Main and compact graph participants are serial and therefore
             * share the larger transient envelope. Per-layer rollback slots
             * remain live across that participant and are added exactly once.
             *
             * For stationary CUDA QFN megakernels, WorkspaceAllocator overlays
             * disjoint stage/family scratch (attention_bytes + vocab_gather_bytes
             * + CompactDecodeOnly persistent_hybrid_snapshot_bytes) with the
             * PrefillOnly blk.1.ple_key floating_projection_bytes bank.
             */
            if (geometry.cuda_qfn_persistent_megakernels && profile.flash_next &&
                !geometry.paged_serving_state &&
                floating_projection_bytes > 0u)
            {
                // Only `cuda_fp32_mapped_redirect` aliases with disjoint stage/family
                // scratch (`attention_bytes + vocab_gather_bytes + persistent_hybrid`);
                // `cuda_blas_matmul_workspace` (4 MiB), `cuda_concurrent_decode_gemv_kpar_partials`
                // (2.5 MiB), and `tp_allreduce_canonical_rank_banks` (0.31 MiB) stay non-overlaid.
                constexpr size_t kCuBLASFixedWorkspaceBytes = 4ULL * 1024ULL * 1024ULL + 4096ULL;
                constexpr size_t kQFNNonOverlaidSharedRuntimeBytes = 4ULL * 1024ULL * 1024ULL;
                const size_t redirect_bytes = floating_projection_bytes > kCuBLASFixedWorkspaceBytes
                    ? (floating_projection_bytes - kCuBLASFixedWorkspaceBytes)
                    : 0u;
                const size_t prefill_base =
                    bytes - attention_bytes - vocab_gather_bytes - redirect_bytes;
                const size_t overlaid_disjoint = checkedAdd(
                    checkedAdd(attention_bytes, vocab_gather_bytes,
                               "QFN overlaid attention and vocabulary scratch"),
                    persistent_hybrid_snapshot_bytes,
                    "QFN overlaid hybrid rollback state");
                const size_t prefill_total = checkedAdd(
                    checkedAdd(
                        prefill_base,
                        std::max(redirect_bytes, overlaid_disjoint),
                        "QFN overlaid workspace envelope"),
                    kQFNNonOverlaidSharedRuntimeBytes,
                    "QFN non-overlaid decode/collective workspace");
                const size_t compact_total = checkedAdd(
                    compact_family_bytes,
                    persistent_hybrid_snapshot_bytes,
                    "QFN compact family with hybrid rollback state");
                bytes = std::max(prefill_total, compact_total);
            }
            else
            {
                bytes = std::max(bytes, compact_family_bytes);
                bytes = checkedAdd(
                    bytes,
                    persistent_hybrid_snapshot_bytes,
                    "retained hybrid MTP rollback state");
            }
        }
        else if (profile.architecture == "nemochonk" && geometry.device.is_gpu())
        {
            // NemoChonk main and compact MTP graph families execute serially and overlay
            // terminal LMHead + collective workspaces; retain the max plus 8 MiB collective/
            // runtime headroom so PMA stays strictly >= observed reusable_workspace_bytes.
            constexpr size_t kNemoChonkSharedRuntimeWorkspaceBytes = 8ULL * 1024ULL * 1024ULL;
            bytes = checkedAdd(
                std::max(bytes, compact_family_bytes),
                kNemoChonkSharedRuntimeWorkspaceBytes,
                "NemoChonk serial graph-family shared runtime workspace");
        }
        else
        {
            /*
             * Non-hybrid families retain the historical conservative sum;
             * they have no typed per-layer state contract that proves a more
             * aggressive alias relationship.
             */
            bytes = checkedAdd(
                bytes,
                compact_family_bytes,
                "retained compact MTP graph family");
        }
    }

    logVramBomLine(
        "workspace_admission_estimate",
        "device=" + geometry.device.toString() +
            " resident_graph_rows=" +
            std::to_string(geometry.resident_graph_rows) +
            " mtp_target_query_rows=" +
            std::to_string(geometry.mtp_target_query_rows) +
            " dense_baseline_bytes=" +
            std::to_string(dense_baseline_bytes) +
            " cuda_quantized_gemm_bytes=" +
            std::to_string(cuda_quantized_gemm_bytes) +
            " rocm_quantized_gemm_bytes=" +
            std::to_string(rocm_quantized_gemm_bytes) +
            " moe_bytes=" + std::to_string(moe_bytes) +
            " gdn_handoff_bytes=" + std::to_string(gdn_handoff_bytes) +
            " attention_bytes=" + std::to_string(attention_bytes) +
            " kv_conversion_bytes=" +
            std::to_string(kv_conversion_bytes) +
            " rope_bytes=" + std::to_string(rope_bytes) +
            " floating_projection_bytes=" +
            std::to_string(floating_projection_bytes) +
            " hybrid_row_scratch_bytes=" +
            std::to_string(hybrid_row_scratch_bytes) +
            " compact_family_bytes=" +
            std::to_string(compact_family_bytes) +
            " persistent_hybrid_snapshot_bytes=" +
            std::to_string(persistent_hybrid_snapshot_bytes) +
            " admitted_bytes=" + std::to_string(bytes));

    return bytes;
}


size_t WorkspaceMemoryEstimator::ropeWorkspaceBytes(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    return exactRoPEWorkspaceBytes(profile, geometry);
}

/** @brief One canonical compiler; callers provide only the two fixed source-owned service scopes. */
static size_t estimateExpertServiceWorkspace(const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,std::span<const ExpertHistogramSource> phases,
    const MoEExpertProjectionOwnership* original_fragment=nullptr)
{
    if (!geometry.device.is_gpu() || profile.expert_count <= 0 ||
        profile.d_model <= 0 || profile.expert_feed_forward_length <= 0)
        throw std::invalid_argument("Prepared GPU service requires original expert geometry");
    if(original_fragment && (original_fragment->intermediateIntervals().empty() ||
       original_fragment->geometry().experts!=profile.expert_count ||
       original_fragment->geometry().model_columns!=profile.d_model ||
       original_fragment->geometry().intermediate_columns!=profile.expert_feed_forward_length))
        throw std::invalid_argument("Prepared GPU fragment service changed original source geometry");
    const int intermediate=original_fragment
        ? original_fragment->projection(WeightRole::MoEExpertUp).rows : profile.expert_feed_forward_length;
    const auto sharding = SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture);
    WorkspaceRequirements requirements;
    bool found = false;
    for (const auto phase : phases)
    {
        const int rows = MoEOverlayCPUServiceMeasurement::rowsForPhase(phase);
        auto current = geometry.device.is_cuda()
            ? MoEWorkspaceBuffers::cudaMoE(rows, profile.d_model,
                  intermediate, original_fragment?profile.expert_count:1, 1)
            : MoEWorkspaceBuffers::rocmMoE(rows, profile.d_model,
                  intermediate, original_fragment?profile.expert_count:1, 1, geometry.gate_up_publication, geometry.down_publication);
        for (const auto& tensor : profile.tensors)
        {
            if (!isRoutedExpertWeight(tensor.name) ||
                !WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry))
                continue;
            auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, sharding, false);
            if(original_fragment) {
                const auto source=routedExpertSourceMatrixShape(tensor,profile);
                const auto local=original_fragment->projection(workspaceSourceRole(tensor,profile,geometry));
                if(!source.valid() || local.source_rows!=source.output_columns ||
                   local.source_columns!=source.input_columns)
                    throw std::invalid_argument("Prepared GPU fragment service lost original projection axes");
                shape={local.rows,local.columns};
            }
            if (!shape.valid())
                throw std::invalid_argument("Prepared GPU service has incomplete projection metadata");
            found = true;
            const bool gate = tensor.name.ends_with(".ffn_gate_exps.weight");
            if (isQuantizedMatrixWeight(tensor))
            {
                if (geometry.device.is_rocm())
                {
                    current.merge(rocm::quantized_gemm_workspace::projectionRequirements(
                        rows, shape.output_columns, shape.input_columns));
                    if (gate)
                    {
                        const std::array columns{shape.output_columns, shape.output_columns};
                        rocm::quantized_gemm_workspace::appendFusedProjectionRequirements(
                            current, rows, columns);
                    }
                }
#ifdef HAVE_CUDA
                else
                {
                    const auto* format = native_quantised_formats::forQuantType(tensor.quant_type);
                    if (!format)
                        throw std::invalid_argument("Prepared GPU service has no original NativeQuantised format");
                    const auto hardware = geometry.device_compute_units != 0
                        ? cuda::NativeQuantisedWorkspaceHardware::checked(
                              geometry.device.ordinal, geometry.device_compute_units)
                        : cuda::NativeQuantisedWorkspaceHardware::withoutSMObservation(geometry.device.ordinal);
                    current.merge(cuda::quantized_gemm_workspace::projectionRequirements(
                        rows, shape.output_columns, shape.input_columns, hardware,
                        cuda::quantized_gemm_workspace::NativeCodebooks{
                            canonicalDeviceVnniCodebookId(*format),
                            canonicalDeviceVnniCodebookId(format->codebook_id)}));
                    if (gate)
                    {
                        const std::array columns{shape.output_columns, shape.output_columns};
                        cuda::quantized_gemm_workspace::appendFusedProjectionRequirements(
                            current, rows, columns, shape.input_columns);
                    }
                }
#endif
            }
            else if (isFloatingWeight(tensor))
            {
                current.merge(geometry.device.is_cuda()
                    ? cuda::floating_gemm_workspace::projectionRequirements(rows, shape.output_columns)
                    : rocm::floating_gemm_workspace::projectionRequirements());
            }
            else
                throw std::invalid_argument("Prepared GPU service has an unsupported source projection");
            if (gate)
                addCudaConcurrentDecodeGemvSideStreamWorkspace(current, geometry.device, rows, 2);
        }
        if(original_fragment)current.merge(TPAllreduceStage::canonicalRankWorkspaceRequirements(
            size_t(rows)*profile.d_model,size_t(original_fragment->participants())));
        requirements.merge(current);
    }
    if (!found)
        throw std::invalid_argument("Prepared GPU service has no owned expert source metadata");
    return requirements.total_bytes_with_alignment();
}

size_t WorkspaceMemoryEstimator::estimatePreparedExpertService(const ModelMemoryProfile &profile,
    const WorkspaceMemoryGeometry &geometry)
{
    constexpr std::array phases{ExpertHistogramSource::DecodeToken,ExpertHistogramSource::PrefillChunk,ExpertHistogramSource::GroupedVerifier};
    return estimateExpertServiceWorkspace(profile,geometry,phases);
}
size_t WorkspaceMemoryEstimator::estimatePreparedExpertService(const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,const MoEExpertProjectionOwnership& original_fragment)
{
    constexpr std::array phases{ExpertHistogramSource::DecodeToken,ExpertHistogramSource::PrefillChunk,
        ExpertHistogramSource::GroupedVerifier};
    return estimateExpertServiceWorkspace(profile,geometry,phases,&original_fragment);
}

size_t WorkspaceMemoryEstimator::estimateStartupExpertService(const ModelMemoryProfile &profile,
    const WorkspaceMemoryGeometry &geometry)
{
    return estimateExpertServiceWorkspace(profile,geometry,kPlanningExpertStartupPhases);
}

size_t WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(
    const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry)
{
    if (geometry.gpu_gdn_retention)
        throw std::invalid_argument("Expert-only workspace cannot own a retained GDN continuation");
    if (!geometry.device.is_gpu() && !geometry.device.is_cpu())
    {
        throw std::runtime_error(
            "Routed-expert participant workspace requires a valid CPU or GPU device");
    }
    if (profile.expert_count <= 0 ||
        profile.expert_used_count <= 0 ||
        profile.expert_feed_forward_length <= 0 ||
        profile.d_model <= 0)
    {
        throw std::runtime_error(
            "Routed-expert participant workspace requires complete MoE geometry");
    }

    const auto [direct_rows, compact_rows] = compactRoutedExpertWorkspaceRows(profile, geometry);
    if (geometry.device.is_cpu())
    {
        auto requirements = cpuSwiGLUWorkspaceRequirements(compact_rows, profile.expert_feed_forward_length);
        const auto sharding = SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture);
        bool found = false;
        for (const auto &tensor : profile.tensors)
        {
            if (!isRoutedExpertWeight(tensor.name) || !WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry)) continue;
            const auto shape = localWorkspaceMatrixShape(tensor, profile, geometry, sharding, false);
            if (!shape.valid()) throw std::invalid_argument("CPU expert admission requires complete source matrix metadata");
            requirements.merge(CPUProjectionWorkspaceContract::sourceNative(tensor.quant_type,
                {.rows = compact_rows, .n = shape.output_columns, .k = shape.input_columns,
                 .workers = geometry.device_compute_units, .execution = geometry.cpu_execution,
                 .numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert}));
            found = true;
        }
        if (!found) throw std::invalid_argument("CPU expert admission has no owned expert source metadata");
        return requirements.total_bytes_with_alignment();
    }

    /*
     * A node-local mapped follower retains MoEExpertComputeStage directly and
     * therefore declares `(direct_rows, model_top_k)`. CPU and other explicit
     * heterogeneous boundaries use MoELocalExpertStage, which declares one
     * compact row per route as `(compact_rows, 1)`. The ROCm requirement is not
     * algebraically interchangeable: router scratch scales with token rows,
     * while grouped execution scratch also depends on top-k. Merge by stable
     * workspace name exactly as the runtime serial-family allocator does.
     */
    WorkspaceRequirements direct_requirements;
    WorkspaceRequirements compact_requirements;
    if (geometry.device.is_cuda())
    {
        direct_requirements = MoEWorkspaceBuffers::cudaMoE(
            direct_rows,
            profile.d_model,
            profile.expert_feed_forward_length,
            profile.expert_count,
            profile.expert_used_count);
        compact_requirements = MoEWorkspaceBuffers::cudaMoE(
            compact_rows,
            profile.d_model,
            profile.expert_feed_forward_length,
            profile.expert_count,
            /*top_k=*/1);
    }
    else
    {
        direct_requirements = MoEWorkspaceBuffers::rocmMoE(
            direct_rows,
            profile.d_model,
            profile.expert_feed_forward_length,
            profile.expert_count,
            profile.expert_used_count, geometry.gate_up_publication, geometry.down_publication);
        compact_requirements = MoEWorkspaceBuffers::rocmMoE(
            compact_rows,
            profile.d_model,
            profile.expert_feed_forward_length,
            profile.expert_count,
            /*top_k=*/1, geometry.gate_up_publication, geometry.down_publication);

        /*
         * The MoE requirement factory owns routing/grouping scratch. Prepared
         * GEMM kernels own a separate graph ABI and are discovered through
         * IWorkspaceConsumer at runtime. Compose that same codebook-neutral
         * ABI here before expert weights consume the remaining physical
         * capacity; a late allocator expansion is intentionally impossible.
         */
        const WorkspaceRequirements gemm_requirements =
            rocmRoutedExpertGemmRequirements(
                profile, geometry, direct_rows, compact_rows);
        direct_requirements.merge(gemm_requirements);
    }
    direct_requirements.merge(compact_requirements);
    size_t bytes = direct_requirements.total_bytes_with_alignment();
    LazyWorkspaceSharding schema(profile);
    WorkspaceMemoryGeometry expert_geometry = geometry;
    expert_geometry.apportioned_routed_experts = true;
    bytes = checkedAdd(
        bytes,
        gpuFloatingPointWorkspaceBytes(
            profile,
            expert_geometry,
            static_cast<size_t>(compact_rows),
            /*routed_only=*/true, schema),
        "CUDA local floating-expert requirements");
    logVramBomLine(
        "workspace_routed_expert_admission_estimate",
        "device=" + geometry.device.toString() +
            " direct_rows=" + std::to_string(direct_rows) +
            " compact_rows=" + std::to_string(compact_rows) +
            " buffers=" +
            std::to_string(direct_requirements.buffers.size()) +
            " admitted_bytes=" + std::to_string(bytes));
    return bytes;
}

size_t WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(const ModelMemoryProfile& profile,
    const WorkspaceMemoryGeometry& geometry,const MoEExpertProjectionOwnership& original)
{
    const auto source=original.geometry();
    if(!geometry.device.is_cpu() || geometry.gpu_gdn_retention || original.intermediateIntervals().empty() ||
       source.experts!=profile.expert_count || source.model_columns!=profile.d_model ||
       source.intermediate_columns!=profile.expert_feed_forward_length || profile.expert_used_count<=0)
        throw std::invalid_argument("CPU joint invocation workspace requires the same original complete source and F fragment");
    (void)weightScopeOwnsEmbedding(geometry.weight_components);
    (void)weightScopeOwnsTerminal(geometry.weight_components);
    const int rows=compactRoutedExpertWorkspaceRows(profile,geometry).second;
    auto requirements=cpuSwiGLUWorkspaceRequirements(rows,original.projection(WeightRole::MoEExpertUp).rows);
    bool found=false;
    for(const auto& tensor:profile.tensors) {
        if(!isRoutedExpertWeight(tensor.name))continue;
        // Actual original MoE parents are layer-owned. This source-bound arm
        // cannot use a terminal/global name as an implicit projection source.
        if(tensor.layer_index<0)throw std::invalid_argument("CPU joint projection requires its original model-global layer");
        if(!((tensor.layer_index>=geometry.first_layer && tensor.layer_index<=geometry.last_layer) ||
             isRetainedMTPSidecarLayer(tensor,profile,geometry)))continue;
        const auto shape=routedExpertSourceMatrixShape(tensor,profile);
        const auto local=original.projection(workspaceSourceRole(tensor,profile,geometry));
        if(!shape.valid() || local.source_rows!=shape.output_columns || local.source_columns!=shape.input_columns)
            throw std::invalid_argument("CPU joint invocation projection differs from original source N/K");
        requirements.merge(CPUProjectionWorkspaceContract::sourceNative(tensor.quant_type,
            {.rows=rows,.n=local.rows,.k=local.columns,.workers=geometry.device_compute_units,
             .execution=geometry.cpu_execution,.numerical_policy=CPUProjectionNumericalPolicy::GPUAlignedExpert}));
        found=true;
    }
    if(!found)throw std::invalid_argument("CPU joint invocation workspace omitted original owned projection sources");
    return requirements.total_bytes_with_alignment();
}

} // namespace llaminar2
