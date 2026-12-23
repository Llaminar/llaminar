/**
 * @file WeightMemoryEstimator.cpp
 * @brief Typed source/prepared weight geometry contributions for physical admission.
 *
 * Estimation follows the same native embedding block contract as materialization.
 * It contributes exact representation bytes to existing admission owners; it is
 * not a second live allocation ledger. Tied lookup and LM-head representations
 * remain distinct physical consumers of one logical source tensor.
 */
#include "loaders/GPUPreparedWeightPoolLayout.h"
#include "loaders/DeepSeekV4SharedFP8WeightRole.h"
#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include "planning/WeightMemoryEstimator.h"
#include "planning/PreparedWeightPhysicalUses.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/WeightShardGeometry.h"
#include "kernels/cpu/gemm/CPUWeightPreparationMemory.h"
#include "loaders/PreparedWeightIdentityContract.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "memory/CPUStorageRoot.h"
#include "execution/moe/MoEExpertProjectionOwnership.h"
#include "kernels/common/NativeEmbeddingLayout.h"
#include "tensors/NativeQuantisedScalePlane.h"
#include "loaders/PreparedWeightRepresentationContract.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "tensors/BlockStructures.h"
#include "tensors/NativeQuantisedFormatInfo.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

/**
 * @file WeightMemoryEstimator.cpp
 * @brief Estimates native and prepared weight memory across CPU and GPU devices.
 *
 * Native estimates mirror GGUF block layouts from BlockStructures.h. GPU estimates
 * mirror the separated native-quantised layout used by WeightVRAMPool/CUDA/ROCm packers:
 * per-32-value payload bytes plus FP16 scales and optional FP16 mins/Q2_K emins.
 * CPU estimates preserve each actual matrix instance and the canonical final allocator footprint.
 */

namespace llaminar2
{
    deepseek4::SharedArithmetic PlanningWeightSourcePolicy::sharedArithmetic(
        DeviceId device, const ModelMemoryProfile &profile) const
    {
        if (!observed_cuda) return deepseek4::resolveSharedArithmetic(device, profile.architecture, deepseek_v4_family);
        observed_cuda->require(device);
        return deepseek4::resolveSharedArithmetic(device, profile.architecture, deepseek_v4_family,
            observed_cuda->sm_major, observed_cuda->sm_minor);
    }

    bool PlanningWeightSourcePolicy::loadsDecodePlanes(DeviceId device, const ModelMemoryProfile &profile) const
    {
        if (sharedArithmetic(device, profile) != deepseek4::SharedArithmetic::HopperFP8K128V2) return false;
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
        if (!observed_cuda)
        {
            const auto &local = cudaHardwareMetadata().at(device.ordinal);
            return deepseek4::decode_flow::admitsDevice(local.sm_major, local.sm_minor, local.sm_count);
        }
#endif
        return !observed_cuda || !observed_cuda->sm_count ||
            deepseek4::decode_flow::admitsDevice(observed_cuda->sm_major, observed_cuda->sm_minor, observed_cuda->sm_count);
    }

    PlanningWeightSourcePolicy PlanningWeightSourcePolicy::current() {
        return {{},debugEnv().gemm.gdn_projection_arithmetic,debugEnv().gemm.moe_router_arithmetic};
    }

    namespace
    {
        struct NativeBlockLayout
        {
            const char *quant_type;
            size_t block_bytes;
            size_t block_elements;
        };

        constexpr NativeBlockLayout kNativeBlockLayouts[] = {
            {"Q4_0", sizeof(Q4_0Block), Q4_0Block::BLOCK_SIZE},
            {"Q4_1", sizeof(Q4_1Block), Q4_1Block::BLOCK_SIZE},
            {"Q5_0", sizeof(Q5_0Block), Q5_0Block::BLOCK_SIZE},
            {"Q5_1", sizeof(Q5_1Block), Q5_1Block::BLOCK_SIZE},
            {"Q8_0", sizeof(Q8_0Block), Q8_0Block::BLOCK_SIZE},
            {"Q8_1", sizeof(Q8_1Block), Q8_1Block::BLOCK_SIZE},
            {"Q2_K", sizeof(Q2_KBlock), Q2_KBlock::BLOCK_SIZE},
            {"Q3_K", sizeof(Q3_KBlock), Q3_KBlock::BLOCK_SIZE},
            {"Q3_K_S", sizeof(Q3_KBlock), Q3_KBlock::BLOCK_SIZE},
            {"Q3_K_M", sizeof(Q3_KBlock), Q3_KBlock::BLOCK_SIZE},
            {"Q3_K_L", sizeof(Q3_KBlock), Q3_KBlock::BLOCK_SIZE},
            {"Q4_K", sizeof(Q4_KBlock), Q4_KBlock::BLOCK_SIZE},
            {"Q4_K_S", sizeof(Q4_KBlock), Q4_KBlock::BLOCK_SIZE},
            {"Q4_K_M", sizeof(Q4_KBlock), Q4_KBlock::BLOCK_SIZE},
            {"Q5_K", sizeof(Q5_KBlock), Q5_KBlock::BLOCK_SIZE},
            {"Q5_K_S", sizeof(Q5_KBlock), Q5_KBlock::BLOCK_SIZE},
            {"Q5_K_M", sizeof(Q5_KBlock), Q5_KBlock::BLOCK_SIZE},
            {"Q6_K", sizeof(Q6_KBlock), Q6_KBlock::BLOCK_SIZE},
            {"Q8_K", sizeof(Q8_KBlock), Q8_KBlock::BLOCK_SIZE},
            {"IQ4_NL", sizeof(IQ4_NLBlock), IQ4_NLBlock::BLOCK_SIZE},
            {"IQ4_XS", sizeof(IQ4_XSBlock), IQ4_XSBlock::BLOCK_SIZE},
            {"IQ2_XXS", sizeof(IQ2_XXSBlock), IQ2_XXSBlock::BLOCK_SIZE},
            {"IQ2_XS", sizeof(IQ2_XSBlock), IQ2_XSBlock::BLOCK_SIZE},
            {"IQ3_XXS", sizeof(IQ3_XXSBlock), IQ3_XXSBlock::BLOCK_SIZE},
            {"IQ2_S", sizeof(IQ2_SBlock), IQ2_SBlock::BLOCK_SIZE},
            {"IQ3_S", sizeof(IQ3_SBlock), IQ3_SBlock::BLOCK_SIZE},
            {"IQ1_S", sizeof(IQ1_SBlock), IQ1_SBlock::BLOCK_SIZE},
            {"IQ1_M", sizeof(IQ1_MBlock), IQ1_MBlock::BLOCK_SIZE},
            {"MXFP4", sizeof(MXFP4Block), MXFP4Block::BLOCK_SIZE},
            {"Q2_0", sizeof(Q2_0Block), Q2_0Block::BLOCK_SIZE},
        };

        const NativeBlockLayout *findNativeBlockLayout(const std::string &quant_type)
        {
            for (const auto &layout : kNativeBlockLayouts)
            {
                if (quant_type == layout.quant_type)
                    return &layout;
            }
            return nullptr;
        }

        float blockBytesPerWeight(size_t block_bytes, size_t block_elements)
        {
            return static_cast<float>(block_bytes) / static_cast<float>(block_elements);
        }

        bool isEmbeddingTensor(const std::string &name)
        {
            return name == "token_embd.weight" || name == "embed_tokens.weight" ||
                   name == "model.embed_tokens.weight";
        }

        bool isLMHeadTensor(const std::string &name)
        {
            return name == "output.weight" ||
                   name.find("lm_head") != std::string::npos;
        }

        /**
         * @brief Identify the three routed-expert parent tensors.
         *
         * Shared experts deliberately use the `shexp` spelling and remain part
         * of the continuation's non-routed model authority. Matching the full
         * suffix avoids treating ordinary dense FFN tensors as expert slabs.
         */
        bool isRoutedExpertTensor(const std::string &name)
        {
            return name.ends_with(".ffn_gate_exps.weight") ||
                   name.ends_with(".ffn_up_exps.weight") ||
                   name.ends_with(".ffn_down_exps.weight");
        }

        bool isQuantizedFormat(const std::string &quant_type)
        {
            return quant_type != "F32" &&
                   quant_type != "F16" &&
                   quant_type != "FP16" &&
                   quant_type != "BF16";
        }

        constexpr size_t kWeightPoolAlignment = 256;

        size_t alignUp(size_t bytes, size_t alignment)
        {
            return (bytes + alignment - 1) & ~(alignment - 1);
        }

        /** @brief Price one model-owned floating representation without overflow. */
        size_t preparedFloatingBytes(size_t elements, DeviceId device, size_t scalar_bytes)
        {
            if (elements >
                std::numeric_limits<size_t>::max() / scalar_bytes)
            {
                throw std::overflow_error(
                    "Prepared floating weight allocation overflows size_t");
            }
            const size_t bytes = elements * scalar_bytes;
            return device.is_gpu()
                       ? alignUp(bytes, kWeightPoolAlignment)
                       : bytes;
        }

        /**
         * @param coded Whether the prepared matrix stores superblock-coded
         *        metadata (gpuPreparedSuperblockCoded for its device/layout).
         * @param complete_columns Whether the matrix spans the source's full K;
         *        a column shard's superblock phase is unknown here, so its
         *        superblock plane is priced at the worst phase (conservative).
         */
        size_t exactGpuPackedMatrixBytes(
            size_t rows,
            size_t columns,
            const NativeQuantisedFormatInfo &format,
            bool coded = false,
            bool complete_columns = true)
        {
            NativeQuantisedPackedRegionSizes regions =
                nativeQuantisedPackedRegionSizes(rows, columns, format);
            if (coded)
            {
                const auto planes = NativeQuantisedMetadataPlaneBytes::coded(
                    canonicalDeviceVnniCodebookId(format), rows, static_cast<uint32_t>(columns / 32),
                    complete_columns ? 0u : 7u);
                regions.scales_bytes = planes.scales;
                regions.mins_bytes = planes.secondary;
                regions.emins_bytes = 0;
            }

            /*
             * WeightVRAMPool starts every independently-addressable region at
             * a 256-byte boundary. Rounding each non-empty region gives the
             * exact aggregate pool contribution except for at most one final
             * trailing alignment unit, and is deliberately conservative for
             * preflight admission.
             */
            size_t bytes = alignUp(regions.payload_bytes, kWeightPoolAlignment);
            bytes += alignUp(regions.scales_bytes, kWeightPoolAlignment);
            if (regions.mins_bytes > 0)
                bytes += alignUp(regions.mins_bytes, kWeightPoolAlignment);
            if (regions.emins_bytes > 0)
                bytes += alignUp(regions.emins_bytes, kWeightPoolAlignment);
            return bytes;
        }

        /** @brief Scale bytes by an exact logical-element subset without under-admission. */
        size_t selectedElementBytes(
            size_t complete_bytes,
            size_t selected_elements,
            size_t complete_elements)
        {
            if (selected_elements == 0u || complete_bytes == 0u)
                return 0u;
            if (selected_elements == complete_elements)
                return complete_bytes;
            if (complete_elements == 0u ||
                selected_elements > complete_elements)
            {
                throw std::invalid_argument(
                    "Weight shard element fraction is outside its source tensor");
            }

            const size_t quotient = complete_bytes / complete_elements;
            const size_t remainder = complete_bytes % complete_elements;
            if (quotient >
                std::numeric_limits<size_t>::max() / selected_elements)
            {
                throw std::overflow_error(
                    "Weight shard byte quotient overflows size_t");
            }
            const size_t quotient_bytes = quotient * selected_elements;
            if (remainder >
                (std::numeric_limits<size_t>::max() - complete_elements + 1u) /
                    selected_elements)
            {
                throw std::overflow_error(
                    "Weight shard byte remainder overflows size_t");
            }
            const size_t remainder_bytes =
                (remainder * selected_elements + complete_elements - 1u) /
                complete_elements;
            if (quotient_bytes >
                std::numeric_limits<size_t>::max() - remainder_bytes)
            {
                throw std::overflow_error(
                    "Weight shard byte total overflows size_t");
            }
            return quotient_bytes + remainder_bytes;
        }

    } // anonymous namespace

    DeviceWeightResidency::DeviceWeightResidency(
        Kind kind,
        int model_expert_count,
        std::vector<int> selected_by_layer)
        : kind_(kind),
          model_expert_count_(model_expert_count),
          selected_by_layer_(std::move(selected_by_layer))
    {
        if (kind_ == Kind::FullModel)
        {
            if (model_expert_count_ != 0 || !selected_by_layer_.empty())
                throw std::invalid_argument(
                    "Full-model weight residency cannot carry routed-expert selections");
            return;
        }
        if (model_expert_count_ <= 0 || selected_by_layer_.empty())
        {
            throw std::invalid_argument(
                "Selected routed-expert residency requires positive model geometry and layer counts");
        }
        for (size_t layer = 0; layer < selected_by_layer_.size(); ++layer)
        {
            const int count = selected_by_layer_[layer];
            if (count < 0 || count > model_expert_count_)
            {
                throw std::invalid_argument(
                    "Selected routed-expert count for layer " +
                    std::to_string(layer) + " is outside [0, " +
                    std::to_string(model_expert_count_) + "]");
            }
        }
    }

    DeviceWeightResidency
    DeviceWeightResidency::continuationWithSelectedRoutedExperts(
        int model_expert_count,
        std::vector<int> selected_by_layer)
    {
        return DeviceWeightResidency(
            Kind::ContinuationWithSelectedRoutedExperts,
            model_expert_count,
            std::move(selected_by_layer));
    }

    DeviceWeightResidency
    DeviceWeightResidency::selectedRoutedExpertsOnly(
        int model_expert_count,
        std::vector<int> selected_by_layer)
    {
        return DeviceWeightResidency(
            Kind::SelectedRoutedExpertsOnly,
            model_expert_count,
            std::move(selected_by_layer));
    }

    bool DeviceWeightResidency::includesNonRoutedWeights() const noexcept
    {
        return kind_ != Kind::SelectedRoutedExpertsOnly;
    }

    DeviceWeightResidency DeviceWeightResidency::withProjectionOwnership(
        const MoEExpertProjectionOwnership &ownership) const
    {
        if (!selectsRoutedExperts() || ownership.geometry().experts != model_expert_count_)
            throw std::invalid_argument("Projection residency requires a matching selected expert inventory");
        auto result = *this;
        result.projection_ownership_ = std::make_shared<const MoEExpertProjectionOwnership>(ownership);
        return result;
    }

    bool DeviceWeightResidency::selectsRoutedExperts() const noexcept
    {
        return kind_ != Kind::FullModel;
    }

    int DeviceWeightResidency::selectedRoutedExpertsForLayer(int layer) const
    {
        if (layer < 0 || static_cast<size_t>(layer) >= selected_by_layer_.size())
        {
            throw std::out_of_range(
                "Routed-expert residency has no owner-map entry for layer " +
                std::to_string(layer));
        }
        return selected_by_layer_[static_cast<size_t>(layer)];
    }

    float WeightMemoryEstimator::getNativeBytesPerWeight(const std::string &quant_type)
    {
        if (quant_type == "F16" || quant_type == "FP16" || quant_type == "BF16")
            return 2.0f;
        if (quant_type == "F32")
            return 4.0f;

        if (const auto *layout = findNativeBlockLayout(quant_type))
            return blockBytesPerWeight(layout->block_bytes, layout->block_elements);

        // Unknown format — assume worst case FP32
        return 4.0f;
    }

    float WeightMemoryEstimator::getCUDAPackedBytesPerWeight(size_t K)
    {
        // CUDA kernels repack Q8_0/Q4_0 into int8 with separate scale arrays.
        // Per-weight: 1 byte (int8 data) + scale overhead amortized over K.
        // Scale = 1 float per group of 32 elements = 4/32 = 0.125 bytes/element.
        // Total ~1.125 bytes/weight for large K, slightly more for small K.
        if (K == 0)
            return 1.125f;
        float scale_overhead = (4.0f * ((static_cast<float>(K) + 31) / 32)) / static_cast<float>(K);
        return 1.0f + scale_overhead;
    }

    float WeightMemoryEstimator::getGPUPackedBytesPerWeight(const std::string &quant_type, size_t K)
    {
        if (quant_type == "F16" || quant_type == "FP16" || quant_type == "BF16")
            return 2.0f;
        if (quant_type == "F32")
            return 4.0f;

        if (const auto *format =
                native_quantised_formats::forQuantType(quant_type))
        {
            const auto physical = canonicalDeviceVnniFormat(*format);
            const auto planes = NativeQuantisedMetadataPlaneBytes::of(
                1u, physical.codebook_id, physical.is_asymmetric, format->has_emins);
            const size_t metadata_bytes = planes.scales + planes.secondary + planes.emins;
            return static_cast<float>(
                       static_cast<size_t>(format->payload_bytes) +
                       metadata_bytes) /
                   32.0f;
        }

        return getCUDAPackedBytesPerWeight(K);
    }

    float WeightMemoryEstimator::getCPUPackedBytesPerWeight(const std::string &quant_type)
    {
        // CPU VNNI packing expands quantized weights for efficient VNNI/AVX512 processing.
        // Q8_0 → int8 with block scales, ~1.125 bytes/weight
        // Q4_0 → dequant to int8 for VNNI, ~1.125 bytes/weight (after expansion)
        // IQ4_NL → dequant to int8, ~1.125 bytes/weight
        if (findNativeBlockLayout(quant_type) != nullptr)
        {
            return 1.125f; // int8 packed with scale overhead
        }
        if (quant_type == "F16" || quant_type == "FP16" || quant_type == "BF16")
            return 2.0f;
        if (quant_type == "F32")
            return 4.0f;
        return 1.125f; // Default: assume int8 packing
    }

    WeightEstimate WeightMemoryEstimator::estimate(
        const ModelMemoryProfile &profile,
        DeviceId device,
        int shard_index,
        int total_shards,
        int first_layer,
        int last_layer,
        const DeviceWeightResidency &residency,
        const std::optional<DeviceShardingAssignment>
            &tensor_parallel_assignment,
        WeightComponentScope components, CPUStoragePlacement native_source_placement,PlanningWeightSourcePolicy source_policy)
    {
        return estimateImpl(profile, device, shard_index, total_shards, first_layer, last_layer, residency,
            tensor_parallel_assignment, components, nullptr, PreparedWeightUseIntent::PublishCreator, native_source_placement,source_policy);
    }

    WeightEstimate WeightMemoryEstimator::estimatePhysical(PreparedWeightPhysicalUses &uses,
        PreparedWeightUseIntent intent, const ModelMemoryProfile &profile, DeviceId device,
        int shard_index, int total_shards, int first_layer, int last_layer,
        const DeviceWeightResidency &residency,
        const std::optional<DeviceShardingAssignment> &tensor_parallel_assignment, WeightComponentScope components, CPUStoragePlacement native_source_placement,PlanningWeightSourcePolicy source_policy)
    {
        uses.requireScope(profile, device, components);
        return estimateImpl(profile, device, shard_index, total_shards, first_layer, last_layer, residency,
            tensor_parallel_assignment, components, &uses, intent, native_source_placement,source_policy);
    }

    WeightEstimate WeightMemoryEstimator::estimateImpl(
        const ModelMemoryProfile &profile,
        DeviceId device,
        int shard_index,
        int total_shards,
        int first_layer,
        int last_layer,
        const DeviceWeightResidency &residency,
        const std::optional<DeviceShardingAssignment>
            &tensor_parallel_assignment,
        WeightComponentScope components, PreparedWeightPhysicalUses *uses, PreparedWeightUseIntent intent,
        CPUStoragePlacement native_source_placement,const PlanningWeightSourcePolicy &source_policy)
    {
        if(source_policy.source_tensor_index)source_policy.source_tensor_index->requireProfile(profile);
        const auto shared_arithmetic = source_policy.sharedArithmetic(device, profile);
        const bool decode_planes = source_policy.loadsDecodePlanes(device, profile);
        const auto sourceRole=[&](const TensorSizeInfo &tensor) {
            if(source_policy.source_tensor_index)
                if(const auto role=source_policy.source_tensor_index->roleForOriginal(tensor))return *role;
            return inferWeightRole(tensor.name);
        };
        if (total_shards <= 0 || shard_index < 0 ||
            shard_index >= total_shards)
        {
            throw std::invalid_argument(
                "Weight memory estimator received an invalid TP shard identity");
        }
        if (tensor_parallel_assignment.has_value() &&
            (total_shards <= 1 ||
             tensor_parallel_assignment->local_rank != shard_index ||
             tensor_parallel_assignment->device != device ||
             !tensor_parallel_assignment->isValid()))
        {
            throw std::invalid_argument(
                "Weight memory estimator TP assignment does not match its physical participant");
        }
        if (last_layer < 0)
        {
            last_layer = profile.n_layers - 1;
        }

        if (residency.selectsRoutedExperts())
        {
            if (profile.expert_count <= 0)
            {
                throw std::invalid_argument(
                    "Selected routed-expert memory planning requires model expert_count metadata");
            }
            if (profile.expert_count != residency.modelExpertCount())
            {
                throw std::invalid_argument(
                    "Routed-expert residency denominator does not match the model profile");
            }
        }

        const bool owns_embedding = weightScopeOwnsEmbedding(components);
        const bool owns_terminal = weightScopeOwnsTerminal(components);

        WeightEstimate est;
        // DEBUG-only per-family (native, device) byte breakdown of this estimate.
        std::unique_ptr<std::map<std::string, std::pair<size_t, size_t>>> debug_families;
        if (Logger::getInstance().shouldLog(LogLevel::VERBOSITY_DEBUG))
            debug_families = std::make_unique<std::map<std::string, std::pair<size_t, size_t>>>();
        const WeightShardGeometryResolver geometry_resolver(
            profile, device, shard_index, total_shards, tensor_parallel_assignment);
        // A sealed canonical head proves presence without rescanning the source.
        // Keep the legacy predicate for aliases not classified as LMHead.
        const bool has_explicit_lm_head = (source_policy.source_tensor_index &&
            source_policy.source_tensor_index->firstTensorWithRole(WeightRole::LMHead).has_value()) || std::any_of(
            profile.tensors.begin(),
            profile.tensors.end(),
            [](const TensorSizeInfo &tensor)
            {
                return isLMHeadTensor(tensor.name);
            });

        // Each call describes one semantic runtime use. A tied vocabulary has
        // one GGUF source but distinct lookup and GEMM representations on GPU.
        // Resolving its output alias through the normal schema also preserves
        // head sharding when it differs from embedding sharding.
        const auto accumulate = [&](const TensorSizeInfo &t, bool count_native)
        {
            const WeightRole role = sourceRole(t);
            // Native ngram capacity belongs to one CPU row-store owner, never
            // to each participant's prepared matrix/embedding representation.
            if (role == WeightRole::ImmutableRowTable) return;
            // Filter by PP layer range
            if (t.layer_index >= 0)
            {
                if (t.layer_index < first_layer || t.layer_index > last_layer)
                    return;
            }

            const bool routed_expert_tensor = isRoutedExpertTensor(t.name);
            if (!routed_expert_tensor && !residency.includesNonRoutedWeights())
                return;

            int selected_routed_experts = profile.expert_count;
            if (routed_expert_tensor && residency.selectsRoutedExperts())
            {
                if (t.layer_index < 0)
                {
                    throw std::invalid_argument(
                        "Routed-expert tensor lacks a model layer index: " + t.name);
                }
                selected_routed_experts =
                    residency.selectedRoutedExpertsForLayer(t.layer_index);
                if (selected_routed_experts == 0 && !residency.projectionOwnership())
                    return;
            }

            const auto geometry = [&] {
                if(source_policy.source_tensor_index)
                    if(const auto view=source_policy.source_tensor_index->classifyOriginal(t)) {
                        if(routed_expert_tensor&&residency.projectionOwnership())return geometry_resolver.resolve(*view,*residency.projectionOwnership(),
                            static_cast<size_t>(selected_routed_experts));
                        return geometry_resolver.resolve(*view,routed_expert_tensor&&residency.selectsRoutedExperts()
                            ?std::optional<size_t>(static_cast<size_t>(selected_routed_experts)):std::nullopt);
                    }
                return routed_expert_tensor && residency.projectionOwnership()
                ? geometry_resolver.resolve(t, *residency.projectionOwnership(),
                    static_cast<size_t>(selected_routed_experts))
                : geometry_resolver.resolve(t,
                    routed_expert_tensor && residency.selectsRoutedExperts()
                        ? std::optional<size_t>(static_cast<size_t>(selected_routed_experts))
                        : std::nullopt);
            }();
            const size_t selected_elements = geometry.elements();
            if (selected_elements == 0)
                return;
            const size_t native = geometry.nativeWindow() ? geometry.nativeWindow()->nativeBytes()
                : selectedElementBytes(t.native_bytes, selected_elements, t.elements);

            if (count_native)
                est.native_bytes += native;

            // Compute the exact runtime representation selected by loading.
            size_t device_size;
            const auto prepared_representation =
                PreparedWeightRepresentationContract::resolve(
                    role, std::string_view(t.quant_type), t.name, profile.architecture,
                    source_policy.gdn_projection_arithmetic, source_policy.moe_router_arithmetic);
            const auto fp8Role = shared_arithmetic == deepseek4::SharedArithmetic::HopperFP8K128V2
                ? deepseek4::sharedFP8MatrixRole(role) : std::nullopt;
            if (fp8Role)
            {
                using G = deepseek4::SharedFP8Geometry;
                const auto &matrix = geometry.matrix();
                if (tensorTypeFromName(t.quant_type) != TensorType::BF16 || !matrix || matrix->instances != 1 ||
                    !deepseek4::sharedFP8MatrixShape(*fp8Role, matrix->rows, matrix->columns))
                    throw std::invalid_argument("DeepSeek-V4 shared FP8 requires an exact local BF16 triplet geometry: tensor=" +
                        t.name + " type=" + t.quant_type + " shard=" + std::to_string(shard_index) + "/" +
                        std::to_string(total_shards) + " resolved=" + (matrix ? std::to_string(matrix->instances) + "x" +
                        std::to_string(matrix->rows) + "x" + std::to_string(matrix->columns) : "no matrix"));
                device_size = alignUp(G::ownerPayloadBytes(*fp8Role), kWeightPoolAlignment);
            }
            else if (device.is_cpu())
            {
                const auto type = tensorTypeFromName(t.quant_type);
                if (!type) throw std::invalid_argument("CPU final weight estimate has unknown original source format: " + t.quant_type);
                const auto operand = PreparedWeightRepresentationContract::operandPrecision(role,*type,t.name,profile.architecture,
                    source_policy.gdn_projection_arithmetic,source_policy.moe_router_arithmetic);
                const auto precision = PreparedWeightRepresentationContract::resolveCPUWeightPrecision(
                    role,*type,WeightPrecision::NATIVE,prepared_representation,operand);
                TensorType final_type=*type;
                if (precision==WeightPrecision::CONVERT_TO_FP32) final_type=TensorType::FP32;
                else if (precision==WeightPrecision::CONVERT_TO_FP16) final_type=TensorType::FP16;
                else if (precision==WeightPrecision::CONVERT_TO_BF16) final_type=TensorType::BF16;
                const auto &matrix=geometry.matrix();
                const auto classification=PreparedWeightIdentityContract::classifyOriginalMatrix(role,device);
                bool gemm=matrix && classification==PreparedGemmClassification::Gemm;
                if (matrix && classification==PreparedGemmClassification::RequiresSchema)
                    gemm=!SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture).isNonGemmWeight(t.name);
                const auto checked_product=[](size_t a,size_t b) {
                    if (b && a>std::numeric_limits<size_t>::max()/b)
                        throw std::overflow_error("CPU final weight physical extent overflows");
                    return a*b;
                };
                const auto placement=native_source_placement;
                const bool floating=final_type==TensorType::FP32 || final_type==TensorType::FP16 || final_type==TensorType::BF16;
                if (gemm && !floating)
                {
                    // Each expert is prepared independently. Padding N only
                    // after flattening E would underprice every short expert.
                    const auto footprint=CPUWeightPreparationMemory::sourceNative(
                        tensorTypeName(final_type),matrix->rows,matrix->columns);
                    device_size=checked_product(placement.physicalBytes<uint8_t>(footprint.persistent_payload_bytes),matrix->instances);
                }
                else if (floating)
                {
                    const size_t instances=gemm?matrix->instances:1;
                    const size_t elements=gemm?checked_product(matrix->rows,matrix->columns):selected_elements;
                    device_size=checked_product(final_type==TensorType::FP32?
                        placement.physicalBytes<float>(elements):placement.physicalBytes<uint16_t>(elements),instances);
                }
                else
                {
                    // Lookup tables, scalar parameters and native resident
                    // parents own their actual encoded root, not VNNI padding.
                    device_size=placement.physicalBytes<uint8_t>(native);
                    if (isEmbeddingTensor(t.name)) est.prepared_embedding_bytes+=device_size;
                }
            }
            else if (device.is_gpu() && role == WeightRole::DeepSeekV4HashTable)
            {
                // The router reads the original integer rows, not a prepared
                // GEMM matrix. Full replicated views have no nativeWindow.
                if (tensorTypeFromName(t.quant_type) != TensorType::INT32 ||
                    prepared_representation != ModelPreparedWeightRepresentation::SourceNative)
                    throw std::invalid_argument("DeepSeek-V4 routed hash table requires original I32 storage");
                device_size = native;
            }
            else if (prepared_representation != ModelPreparedWeightRepresentation::SourceNative)
            {
                /*
                 * These bytes replace the source codebook in the persistent
                 * execution pool. The same typed contract is consumed by
                 * WeightManager before it constructs that pool.
                 */
                device_size = preparedFloatingBytes(selected_elements, device,
                    prepared_representation == ModelPreparedWeightRepresentation::FP16 ? sizeof(uint16_t) : sizeof(float));
            }
            else if (device.is_gpu())
            {
                if (isEmbeddingTensor(t.name) &&
                    isQuantizedFormat(t.quant_type) &&
                    profile.d_model > 0)
                {
                    /*
                     * GPU embedding lookup consumes original native source blocks,
                     * not a requantized or GEMM-native packed representation.
                     * A model with tied output weights also needs a separate
                     * GEMM representation because the LM head performs a
                     * matrix multiply over the same logical source tensor.
                     */
                    if (selected_elements %
                            static_cast<size_t>(profile.d_model) !=
                        0u)
                    {
                        throw std::invalid_argument(
                            "Prepared embedding TP slice is not row integral: " +
                            t.name);
                    }
                    const size_t local_rows =
                        selected_elements /
                        static_cast<size_t>(profile.d_model);
                    device_size =
                        NativeEmbeddingLayout::forFormat(
                            t.quant_type, local_rows, profile.d_model).byte_size;
                    est.prepared_embedding_bytes += device_size;

                }
                else
                {
                    if (geometry.nativeWindow() && (!geometry.matrix() || isDeepSeekV4NativeOperandRole(role)))
                    {
                        // Sinks and wo_a use independent exact native device views.
                        device_size = native;
                    }
                    else if (geometry.nativeWindow() && !isQuantizedFormat(t.quant_type))
                    {
                        // Floating GEMM still occupies one aligned region in
                        // the existing prepared GPU pool.
                        device_size = alignUp(native, kWeightPoolAlignment);
                    }
                    else if (const auto *format = native_quantised_formats::forQuantType(t.quant_type);
                             format && t.K > 0)
                    {
                        // Packing is a function of N and K, not merely N*K.
                        // In particular an input shard keeps every output row;
                        // reinterpreting it as fewer full-K rows can underprice
                        // row/block padding on both CUDA and ROCm.
                        const auto &matrix = geometry.matrix();
                        const size_t rows = matrix
                            ? matrix->rows * matrix->instances : selected_elements / t.K;
                        const size_t columns = matrix ? matrix->columns : t.K;
                        // Immutable source-native weights on a codable device
                        // store superblock-coded metadata (same predicate as the pool).
                        const bool coded = gpuPreparedSuperblockCoded(
                            *format, GPUPreparedWeightPoolLayout::SourceNative, device);
                        // A native-window shard is whole-source-block aligned.
                        // The generic TP shape does not authenticate its column
                        // origin, so other column subsets keep their existing
                        // worst-phase policy.
                        device_size = exactGpuPackedMatrixBytes(rows, columns, *format, coded,
                            geometry.nativeWindow().has_value() || columns == static_cast<size_t>(t.K));
                    }
                    else
                    {
                        const float bytes_per_weight =
                            getGPUPackedBytesPerWeight(t.quant_type, t.K);
                        device_size = static_cast<size_t>(
                            static_cast<float>(selected_elements) *
                            bytes_per_weight);
                    }
                }
            }
            else
                throw std::invalid_argument("Final weight estimate requires a CPU or GPU allocator");
            if (uses && std::holds_alternative<PreparedWeightPhysicalAlias>(
                    uses->record(profile, device, t, geometry, geometry_resolver.sourceStorageView(t), intent)))
            {
                // The actual prepared store retains the earlier root and its
                // original owner. Native source inventory stays descriptive;
                // this logical use requires no second persistent allocation.
                return;
            }
            if (device.is_gpu() && isEmbeddingTensor(t.name) &&
                !isQuantizedFormat(t.quant_type))
            {
                // "Prepared" describes the graph-ready lookup view, not only
                // a derived quantized representation. Native floating lookup reads a
                // raw device allocation prepared by WeightManager. Publish its
                // existing bytes as a component so a mirrored vocabulary view
                // is admitted beside the primary shard. This is a subset of
                // device_bytes, never a second primary allocation charge.
                est.prepared_embedding_bytes += device_size;
            }
            if (isLMHeadTensor(t.name))
                est.lm_head_bytes += device_size;
            // The original BF16 weight stays the operand of every other program.
            // The counted query wave and the decode dataflow own exact FP8 planes
            // in the same persistent pool. Price them only after physical aliases
            // have been removed.
            const auto exact_projection = shared_arithmetic == deepseek4::SharedArithmetic::HopperFP8K128V2
                ? deepseek4::ProjectionFP8Identity::parse(t.name) : std::nullopt;
            if (exact_projection && (!deepseek4::servesDecodeOnly(exact_projection->role) ||
                (decode_planes && tensorTypeFromName(t.quant_type) == TensorType::BF16)))
            {
                const auto &matrix = geometry.matrix();
                if (!matrix || matrix->instances != 1 || tensorTypeFromName(t.quant_type) != TensorType::BF16)
                    throw std::invalid_argument("DeepSeek-V4 FP8 projection requires a local BF16 matrix: " + t.name);
                const deepseek4::ProjectionFP8Layout layout(matrix->rows, matrix->columns);
                if (selected_elements != layout.plane().codes || native != selected_elements * sizeof(std::uint16_t))
                    throw std::invalid_argument("DeepSeek-V4 FP8 projection lost its original BF16 extent: " + t.name);
                device_size += alignUp(layout.plane().bytes(), kWeightPoolAlignment);
            }
            est.device_bytes += device_size;
            if (debug_families)
            {
                // Collapse "blk.N." so one row summarizes a tensor family per format.
                std::string family = t.name;
                if (family.rfind("blk.", 0) == 0)
                    if (const auto dot = family.find('.', 4); dot != std::string::npos)
                        family = "blk.N" + family.substr(dot);
                auto &row = (*debug_families)[family + " " + t.quant_type];
                row.first += native;
                row.second += device_size;
            }
        };

        const auto addTensor=[&](const TensorSizeInfo &t) {
            if (t.layer_index < 0 && components == WeightComponentScope::LayersOnly)
                return;
            if (isEmbeddingTensor(t.name))
            {
                if (owns_embedding)
                    accumulate(t, true);
                if (owns_terminal && !has_explicit_lm_head && residency.includesNonRoutedWeights())
                {
                    auto head = t;
                    head.name = "output.weight";
                    const auto before = est.device_bytes;
                    const auto previous_head = est.lm_head_bytes;
                    accumulate(head, !owns_embedding);
                    const auto tied_bytes = est.lm_head_bytes - previous_head;
                    est.tied_lm_head_bytes += tied_bytes;
                    // Floating CPU execution borrows the SAME genuine final
                    // raw owner. Native lookup bytes and VNNI packed output
                    // are distinct physical layouts on CPU as well as GPU.
                    const auto original_type=tensorTypeFromName(t.quant_type);
                    if (device.is_cpu() && owns_embedding && original_type &&
                        (*original_type==TensorType::FP32 || *original_type==TensorType::FP16 || *original_type==TensorType::BF16))
                        est.device_bytes = before;
                }
                return;
            }
            if (!owns_terminal &&
                (isLMHeadTensor(t.name) || sourceRole(t) == WeightRole::OutputNorm))
                return;
            accumulate(t, true);
        };

        if(source_policy.source_tensor_index) {
            for(const auto index:source_policy.source_tensor_index->globalTensorIndices())addTensor(profile.tensors[index]);
            source_policy.source_tensor_index->forEachLayerTensor(std::max(0,first_layer),last_layer,
                [&](size_t index){addTensor(profile.tensors[index]);});
        } else for(const auto &tensor:profile.tensors)addTensor(tensor);

        if (debug_families)
            for (const auto &[family, bytes] : *debug_families)
                LOG_DEBUG("[WeightMemoryEstimator] device=" << device.to_string() << " family=" << family
                          << " native_bytes=" << bytes.first << " device_bytes=" << bytes.second);
        return est;
    }

} // namespace llaminar2
