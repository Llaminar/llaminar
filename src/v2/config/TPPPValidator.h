/**
 * @file TPPPValidator.h
 * @brief Model-aware validation for Tensor Parallelism and Pipeline Parallelism configurations
 *
 * Validates that TP/PP configurations are compatible with the loaded model's architecture.
 * Structural calls authenticate original consumer geometry without inventing
 * participants. The runner's post-plan call borrows its resolved LocalTP order
 * to authenticate exactly the assignment retained by weight and PMA owners.
 *
 * Validation Categories:
 * 1. Rank-local TP - validate the exact uneven/GQA-aware sharding assignment
 * 2. Uniform TP - validate cross-rank head/dimension divisibility
 * 3. PP Layer Assignment - Layers must divide evenly across PP stages
 * 4. Domain Configuration - Named domains must have valid head assignments
 * 5. Proportional TP - Weighted splits must result in integer head counts
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once


#include "OrchestrationConfig.h"
#include "TensorParallelConfig.h"
#include "planning/TensorParallelSourceDeclaration.h"
#include "models/ModelCapabilities.h"
#include "models/deepseek4/DeepSeekV4TopologySupport.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4DenseCUDADomain.h"
#include "models/deepseek41/DeepSeekV41TensorParallel.h"
#include <algorithm>
#include <span>
#include "../interfaces/IModelContext.h"
#include <vector>
#include <string>
#include <sstream>
#include <cmath>

namespace llaminar2
{

    /**
     * @brief Result of TP/PP validation against model context
     */
    struct TPPPValidationResult
    {
        bool valid = true;
        std::vector<std::string> errors;
        std::vector<std::string> warnings;

        /**
         * @brief Add an error (sets valid = false)
         */
        void addError(const std::string &error)
        {
            valid = false;
            errors.push_back(error);
        }

        /**
         * @brief Add a warning (does not affect validity)
         */
        void addWarning(const std::string &warning)
        {
            warnings.push_back(warning);
        }

        /**
         * @brief Format all errors and warnings for logging
         */
        std::string toString() const
        {
            std::ostringstream oss;
            if (!errors.empty())
            {
                oss << "Errors:\n";
                for (const auto &e : errors)
                {
                    oss << "  - " << e << "\n";
                }
            }
            if (!warnings.empty())
            {
                oss << "Warnings:\n";
                for (const auto &w : warnings)
                {
                    oss << "  - " << w << "\n";
                }
            }
            return oss.str();
        }
    };

    /**
     * @brief Typed structural-versus-resolved assignment validation boundary.
     *
     * Structural validation never claims a physical assignment. Production
     * passes its already-created LocalTP membership after plan/context setup.
     */
    class TPPPAssignmentMembership final
    {
    public:
        /** @return Source/grain-only validation, with no physical endpoint assertion. */
        static TPPPAssignmentMembership structural() {return {};}
        /**
         * @brief Borrow exact already-resolved rank-local membership for this call.
         * @param devices Original context/domain order; no IDs are synthesized.
         * @return Checked nonempty membership value, retaining no independent inventory.
         */
        static TPPPAssignmentMembership resolved(std::span<const GlobalDeviceAddress> devices)
        {
            if(devices.empty())throw std::invalid_argument("physical TP validation lacks resolved endpoints");
            TPPPAssignmentMembership result;result.devices_=devices;return result;
        }
        /** @return Whether this call authenticates an actual physical assignment. */
        bool isPhysical() const noexcept {return !devices_.empty();}
        /** @return Original borrowed endpoint order, valid through the validator call. */
        std::span<const GlobalDeviceAddress> devices() const noexcept {return devices_;}
    private:
        std::span<const GlobalDeviceAddress> devices_;
    };

    /**
     * @brief Validator for TP/PP configurations against model architecture
     *
     * Performs comprehensive validation that the requested parallelism configuration
     * is compatible with the loaded model's architecture (head counts, dimensions, etc.).
     *
     * Usage:
     *   auto result = TPPPValidator::validate(config, model_ctx);
     *   if (!result.valid) {
     *       LOG_ERROR("TP/PP validation failed:\n" << result.toString());
     *       return false;
     *   }
     */
    class TPPPValidator
    {
    public:
        /**
         * @brief Validate TP/PP configuration against model context
         *
         * @param config Orchestration configuration
         * @param model Model context with architecture parameters
         * @param membership Structural source-only contract or existing resolved LocalTP endpoint authority.
         * @return Validation result with errors and warnings
         */
        static TPPPValidationResult validate(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPAssignmentMembership membership=TPPPAssignmentMembership::structural())
        {
            TPPPValidationResult result;

            // =====================================================================
            // 1. CPU Layers Validation (always runs, even without TP/PP)
            // =====================================================================

            validateCPULayers(config, model, result);
            validateModelCapabilities(config, model, result);

            // Overlay normalization retires simple selectors after installing
            // its named domain. A scalar selector therefore does not mean the
            // canonical physical assignment is scalar or already validated.
            if (config.tp_degree == 1 && config.pp_degree == 1 && !config.usesNamedDomains())
            {
                return result;
            }

            // =====================================================================
            // 2. Tensor Parallelism Validation
            // =====================================================================

            if (config.tp_degree > 1)
            {
                if (config.tp_scope == TPScope::RANK_LOCAL)
                {
                    validateRankLocalTPAssignment(config, model, result,membership);
                }
                else
                {
                    validateTPHeadDivisibility(config, model, result);
                    validateTPDimensionDivisibility(config, model, result);
                    validateTPProportionalWeights(config, model, result);
                }
            }

            // =====================================================================
            // 3. Pipeline Parallelism Validation
            // =====================================================================

            if (config.pp_degree > 1)
            {
                validatePPLayerAssignment(config, model, result);
            }

            // =====================================================================
            // 4. Named Domain Validation (Advanced)
            // =====================================================================

            if (config.usesNamedDomains())
            {
                validateNamedDomains(config, model, result);
            }

            // =====================================================================
            // 5. Combined TP + PP Validation
            // =====================================================================

            if (config.tp_degree > 1 && config.pp_degree > 1)
            {
                validateCombinedTPPP(config, model, result);
            }

            return result;
        }

    private:
        /**
         * @brief Reject runtime features the model's capability record does not declare.
         *
         * Learned MTP and pipeline splits are admitted only where the record
         * says so. A model with the original-CUDA-domain dense TP contract
         * (DeepSeek-V4) admits multi-participant dense owners only as its
         * complete native CUDA text continuation, one request and FP32
         * collectives; ordinary single-continuation ExpertOverlay remains
         * independent. DSpark pairing is decided (currently rejected) in planning.
         *
         * The scalar degrees alone are not sufficient: a MoE request's simple
         * TP selectors are retired when its single-domain ExpertOverlay is
         * installed (tp_degree becomes 1), before this validation runs. See
         * DeepSeekV4TopologySupport.h for that contract.
         */
        static void validateModelCapabilities(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            const auto caps = modelCapabilitiesOf(model.architecture());
            if (config.mtp.enabled && !caps.learned_mtp)
                result.addError(std::string(caps.learned_mtp_message));
            if (caps.dense_tensor_parallel == ModelDenseTensorParallel::OriginalDomainFP32 &&
                denseOwnerParticipantCount(config) > 1)
            {
                try
                {
                    const auto *const plan = config.moe_routed_expert_plan.get();
                    const auto *const source = model.ggufDirectory();
                    if (!plan || !source)
                    {
                        result.addError(deepseek4::kDenseTensorParallelDomainRequired);
                    }
                    else if (model.architecture() == kDeepSeekV41Architecture)
                    {
                        (void)deepSeekV41DenseCards(*plan);
                        if (config.batch_size != 1) throw std::invalid_argument(std::string(caps.single_request_message));
                        if (config.tp_allreduce_precision_override != "fp32") throw std::invalid_argument("DeepSeek V4.1: the cards add their parts in FP32");
                    }
                    else
                    {
                        const DeepSeekV4Config exact(*source);
                        const auto geometry = DeepSeekV4MemoryGeometry::fromConfig(exact);
                        const auto bound = deepseek4::DenseDomain::bind(*plan, geometry);
                        // --mmproj is admitted on CUDA: rank admission seals rooted image
                        // publication from the original continuation member.
                        // A server can take more requests in one session, so its rank plan checks their number (DenseTPAdmission).
                        const bool precision_ok = bound.isCPU()
                            ? (config.tp_allreduce_precision_override.empty() ||
                               config.tp_allreduce_precision_override == "fp16" ||
                               config.tp_allreduce_precision_override == "bf16" ||
                               config.tp_allreduce_precision_override == "fp32")
                            : (config.tp_allreduce_precision_override == "fp32");
                        if ((config.batch_size != 1 && !config.servesRequests()) || !precision_ok)
                            throw std::invalid_argument("DeepSeek-V4 dense TP requires one request and FP32 collective precision");
                    }
                }
                catch (const std::invalid_argument &error)
                {
                    result.addError(error.what());
                }
            }
            if (!caps.pipeline_parallel && (config.pp_degree > 1 || config.pp_stage_definitions.size() > 1))
                result.addError(std::string(caps.pipeline_parallel_message));
        }

        /**
         * @brief Largest participant count of any domain that owns dense (non-routed-expert) work.
         * @param config Authored or canonical configuration.
         * @return 1 for a single dense owner; otherwise the widest dense domain.
         *
         * Covers every representation a dense TP domain can take before graph
         * construction: the simple selectors (scalar degrees and --tp-devices),
         * the continuation, base-model and shared-expert roles of an
         * ExpertOverlay plan (the canonical form of MoE simple TP and of
         * compact tiers), and the domains named by pipeline stages. Routed
         * expert tiers are deliberately excluded: they own no dense work.
         */
        static std::size_t denseOwnerParticipantCount(const OrchestrationConfig &config)
        {
            std::size_t widest = 1;
            const auto widen = [&](std::size_t participants) { widest = std::max(widest, participants); };
            for (const int degree : {config.tp_degree, config.tp_local_degree, config.tp_global_degree})
                widen(static_cast<std::size_t>(std::max(degree, 1)));
            widen(config.tp_devices.size());
            if (const auto *plan = config.moe_routed_expert_plan.get(); plan && plan->usesExpertOverlayAuthority())
                for (const auto &domain : plan->domains)
                    if (isOverlayDenseRole(*plan, domain.name))
                        widen(domain.participants.size());
            for (const auto &stage : config.pp_stage_definitions)
                for (const auto &domain : config.domain_definitions)
                    if (domain.name == stage.domain_name)
                        widen(domain.devices.size());
            return widest;
        }

        /**
         * @brief Validate the exact assignment production LocalTP will consume.
         *
         * Rank-local TP supports uneven query-head partitions and replicates
         * KV heads when GQA exposes fewer KV heads than participants. The old
         * divisibility preflight contradicted that implementation and rejected
         * configurations after capacity planning had already admitted them.
         * Reusing @ref TensorParallelConfig makes admission and weight slicing
         * share one accounting authority.
         */
        static void validateRankLocalTPAssignment(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result,
            TPPPAssignmentMembership membership=TPPPAssignmentMembership::structural())
        {
            try
            {
                if (modelCapabilitiesOf(model.architecture()).dense_tensor_parallel ==
                        ModelDenseTensorParallel::OriginalDomainFP32 &&
                    config.moe_routed_expert_plan && model.ggufDirectory())
                {
                    const auto count = config.tp_devices.size();
                    if (count > 1 && model.architecture() == kDeepSeekV41Architecture)
                    {
                        if (deepSeekV41DenseCards(*config.moe_routed_expert_plan).participants != config.tp_devices)
                            throw std::invalid_argument("DeepSeek V4.1: the cards of the dense layers are not those of the expert tier");
                        return;
                    }
                    if (count > 1)
                    {
                        const DeepSeekV4Config exact(*model.ggufDirectory());
                        const auto geometry = DeepSeekV4MemoryGeometry::fromConfig(exact);
                        const auto checked = deepseek4::DenseCUDADomain::bind(*config.moe_routed_expert_plan, geometry);
                        if (checked.domain().participants != config.tp_devices)
                            throw std::invalid_argument("DeepSeek-V4 dense TP assignment names another physical domain");
                        return;
                    }
                    // A singleton still follows the generic single-device checks.
                }
                if(model.architecture()=="qwen4exp")
                {
                    const auto *directory=model.ggufDirectory();
                    if(!directory)throw std::invalid_argument("QFN TP validation lacks original source directory");
                    const Qwen4ExpConfig original(*directory);
                    const auto grain=QueryHeadPartitionDeclaration::fromOriginalConsumers(
                        original.sparseAttention().query_heads,originalQfnTPConsumers(original));
                    if(config.tp_degree<1 || config.tp_degree>grain.originalQueryHeads()/grain.granularity())
                        throw std::invalid_argument("TP degree exceeds original complete query-consumer groups");
                    if(!membership.isPhysical())return; // explicitly structural: no physical split/proof
                    if(membership.devices().size()!=std::size_t(config.tp_degree))
                        throw std::invalid_argument("physical TP validation membership differs from declared degree");
                    std::vector<DeviceId> devices;
                    for(const auto &address:membership.devices())devices.push_back(address.toLocalDeviceId());
                    const auto dense=config.moe_routed_expert_plan
                        ?config.moe_routed_expert_plan->continuation_domain_spec.effectiveDensePolicy():DenseParallelPolicy::TensorParallel;
                    const auto source=resolveQfnTPDeclaration(*directory,
                        config.pp_degree==1 && (!config.moe_routed_expert_plan || config.moe_routed_expert_plan->domains.size()==1)
                            ?TensorParallelMainPlacement::FullMainRankLocal:TensorParallelMainPlacement::OtherDeclared,
                        config.mtp,dense,devices);
                    const auto assignment=source.partition(devices,config.tp_weights,model.feedForwardLength(),model.vocabSize());
                    source.validate(assignment,devices);
                    for(const auto &local:assignment.assignments())for(const auto &gdn:originalQfnTPConsumers(original))
                        if(!GDNHeadAssignment::hasIntegralKeyHeadBoundaries(gdn.key_heads,gdn.value_heads,
                            local.head_start,local.head_count,original.sparseAttention().query_heads))
                            throw std::invalid_argument("actual TP assignment cuts an original retained GDN consumer");
                    return;
                }
                TensorParallelConfig assignment;
                if (config.tp_weights.empty())
                {
                    assignment = TensorParallelConfig::equalSplit(
                        config.tp_degree,
                        model.headCount(),
                        model.headCountKV(),
                        model.feedForwardLength(),
                        model.vocabSize());
                }
                else
                {
                    std::vector<DeviceId> devices;
                    devices.reserve(
                        static_cast<std::size_t>(config.tp_degree));
                    for (int rank = 0; rank < config.tp_degree; ++rank)
                        devices.push_back(DeviceId::cuda(rank));
                    assignment = TensorParallelConfig::proportionalSplit(
                        devices,
                        config.tp_weights,
                        model.headCount(),
                        model.headCountKV(),
                        model.feedForwardLength(),
                        model.vocabSize());
                }

                const std::string error = assignment.validationError();
                if (!error.empty())
                {
                    result.addError(
                        "Rank-local TP assignment is incompatible with the model: " +
                        error);
                    return;
                }
                if (assignment.totalHeads() != model.headCount() ||
                    assignment.totalKVHeads() != model.headCountKV() ||
                    assignment.totalDFF() != model.feedForwardLength() ||
                    assignment.totalVocab() != model.vocabSize())
                {
                    result.addError(
                        "Rank-local TP assignment does not cover the complete model geometry");
                }
            }
            catch (const std::exception &error)
            {
                result.addError(
                    std::string("Rank-local TP assignment is incompatible with the model: ") +
                    error.what());
            }
        }

        static int decoderLayerCountExcludingTrailingMTP(const IModelContext &model)
        {
            int n_layers = model.blockCount();
            if (n_layers <= 0)
            {
                return n_layers;
            }

            const std::string trailing_nextn_fc =
                "blk." + std::to_string(n_layers - 1) + ".nextn.eh_proj.weight";
            if (model.hasTensor(trailing_nextn_fc))
            {
                return n_layers - 1;
            }

            return n_layers;
        }

        // =========================================================================
        // TP Validation Helpers
        // =========================================================================

        /**
         * @brief Validate that head counts are divisible by TP degree
         *
         * Checks:
         * - n_kv_heads % tp_degree == 0 (for K/V projection sharding)
         * - n_heads % tp_degree == 0 (for Q projection sharding)
         */
        static void validateTPHeadDivisibility(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            int n_heads = model.headCount();
            int n_kv_heads = model.headCountKV();
            int tp_degree = config.tp_degree;

            // KV heads divisibility (critical for K/V projection sharding;
            // MQA architectures such as NemoChonk and DeepSeek-V4.1 replicate their single KV head across TP ranks).
            const bool replicated_single_kv = (n_kv_heads == 1 && (model.architecture() == "nemochonk" || model.architecture() == kDeepSeekV41Architecture));
            if (!replicated_single_kv && n_kv_heads % tp_degree != 0)
            {
                std::ostringstream oss;
                oss << "TP degree " << tp_degree << " is incompatible with model: "
                    << "n_kv_heads=" << n_kv_heads << " is not divisible by " << tp_degree << ". "
                    << "Valid TP degrees for this model: ";

                // Suggest valid TP degrees
                bool first = true;
                for (int d = 1; d <= n_kv_heads; ++d)
                {
                    if (n_kv_heads % d == 0)
                    {
                        if (!first)
                            oss << ", ";
                        oss << d;
                        first = false;
                    }
                }
                result.addError(oss.str());
            }

            // Query heads divisibility (critical for Q projection sharding)
            if (n_heads % tp_degree != 0)
            {
                std::ostringstream oss;
                oss << "TP degree " << tp_degree << " is incompatible with model: "
                    << "n_heads=" << n_heads << " is not divisible by " << tp_degree << ". "
                    << "Valid TP degrees for this model: ";

                bool first = true;
                for (int d = 1; d <= n_heads; ++d)
                {
                    if (n_heads % d == 0)
                    {
                        if (!first)
                            oss << ", ";
                        oss << d;
                        first = false;
                    }
                }
                result.addError(oss.str());
            }

            // GQA ratio check (should always pass if model is valid)
            if (n_kv_heads > 0 && n_heads % n_kv_heads != 0)
            {
                result.addWarning("Model has non-standard GQA ratio: n_heads=" +
                                  std::to_string(n_heads) + " not divisible by n_kv_heads=" +
                                  std::to_string(n_kv_heads));
            }
        }

        /**
         * @brief Validate that key dimensions are divisible by TP degree
         *
         * Checks:
         * - ffn_hidden % tp_degree == 0 (for Gate/Up projection sharding)
         * - vocab_size % tp_degree == 0 (for LM head sharding + AllGather logits)
         * - embedding_dim % tp_degree == 0 (soft check, only warning)
         */
        static void validateTPDimensionDivisibility(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            int tp_degree = config.tp_degree;
            int ffn_hidden = model.feedForwardLength();
            int vocab_size = model.vocabSize();
            int embedding_dim = model.embeddingLength();

            // FFN hidden dimension (critical for Gate/Up sharding)
            if (ffn_hidden % tp_degree != 0)
            {
                std::ostringstream oss;
                oss << "TP degree " << tp_degree << " is incompatible with model: "
                    << "ffn_hidden=" << ffn_hidden << " is not divisible by " << tp_degree;
                result.addError(oss.str());
            }

            // Vocab size (critical for LM head column sharding)
            if (vocab_size % tp_degree != 0)
            {
                std::ostringstream oss;
                oss << "TP degree " << tp_degree << " is incompatible with model: "
                    << "vocab_size=" << vocab_size << " is not divisible by " << tp_degree << ". "
                    << "LM head output will require padding or will produce incorrect logit indices.";
                result.addError(oss.str());
            }

            // Embedding dimension (soft check - some sharding modes don't require this)
            if (embedding_dim % tp_degree != 0)
            {
                result.addWarning("embedding_dim=" + std::to_string(embedding_dim) +
                                  " is not divisible by TP degree " + std::to_string(tp_degree) +
                                  ". This may affect certain embedding sharding modes.");
            }
        }

        /**
         * @brief Validate proportional TP weights result in integer head assignments
         *
         * When using --tp-weights, each device must get a whole number of heads.
         * E.g., with 28 heads and weights [0.73, 0.27], device 0 gets 20.44 heads (invalid!)
         */
        static void validateTPProportionalWeights(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            if (config.tp_weights.empty())
            {
                return; // No proportional weights, skip
            }

            int n_heads = model.headCount();
            int n_kv_heads = model.headCountKV();

            // Check query head assignment
            int total_assigned_heads = 0;
            for (size_t i = 0; i < config.tp_weights.size(); ++i)
            {
                float weight = config.tp_weights[i];
                float heads_f = weight * n_heads;
                int heads_i = static_cast<int>(std::round(heads_f));

                // Check if fractional (more than 0.01 difference from nearest integer)
                if (std::abs(heads_f - heads_i) > 0.01f)
                {
                    std::ostringstream oss;
                    oss << "Proportional TP weight " << weight << " for device " << i
                        << " results in fractional head count: " << heads_f << " Q heads. "
                        << "Adjust weights to produce integer head counts.";
                    result.addError(oss.str());
                }

                // Check minimum heads per device
                if (heads_i < 1)
                {
                    std::ostringstream oss;
                    oss << "Proportional TP weight " << weight << " for device " << i
                        << " results in " << heads_i << " Q heads. Each device must have >= 1 head.";
                    result.addError(oss.str());
                }

                total_assigned_heads += heads_i;
            }

            // Verify total matches
            if (total_assigned_heads != n_heads)
            {
                result.addWarning("Proportional head assignment totals " +
                                  std::to_string(total_assigned_heads) + " Q heads, model has " +
                                  std::to_string(n_heads) + ". Rounding may cause imbalance.");
            }

            // Same check for KV heads
            int total_assigned_kv = 0;
            for (size_t i = 0; i < config.tp_weights.size(); ++i)
            {
                float weight = config.tp_weights[i];
                float kv_heads_f = weight * n_kv_heads;
                int kv_heads_i = static_cast<int>(std::round(kv_heads_f));

                if (std::abs(kv_heads_f - kv_heads_i) > 0.01f)
                {
                    std::ostringstream oss;
                    oss << "Proportional TP weight " << weight << " for device " << i
                        << " results in fractional KV head count: " << kv_heads_f << " KV heads. "
                        << "Adjust weights to produce integer head counts.";
                    result.addError(oss.str());
                }

                if (kv_heads_i < 1)
                {
                    std::ostringstream oss;
                    oss << "Proportional TP weight " << weight << " for device " << i
                        << " results in " << kv_heads_i << " KV heads. Each device must have >= 1 KV head.";
                    result.addError(oss.str());
                }

                total_assigned_kv += kv_heads_i;
            }

            if (total_assigned_kv != n_kv_heads)
            {
                result.addWarning("Proportional KV head assignment totals " +
                                  std::to_string(total_assigned_kv) + " KV heads, model has " +
                                  std::to_string(n_kv_heads) + ". Rounding may cause imbalance.");
            }
        }

        // =========================================================================
        // PP Validation Helpers
        // =========================================================================

        /**
         * @brief Validate PP layer assignment
         *
         * Checks:
         * - n_layers % pp_degree == 0 (for equal split)
         * - PP stage definitions cover all layers
         * - No overlapping or missing layers
         */
        static void validatePPLayerAssignment(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            int n_layers = decoderLayerCountExcludingTrailingMTP(model);
            int pp_degree = config.pp_degree;

            // For EQUAL split mode, layers must be evenly divisible
            if (config.pp_split == PPSplitMode::EQUAL)
            {
                if (n_layers % pp_degree != 0)
                {
                    std::ostringstream oss;
                    oss << "PP degree " << pp_degree << " with EQUAL split is incompatible with model: "
                        << "n_layers=" << n_layers << " is not divisible by " << pp_degree << ". "
                        << "Use --pp-split weighted or manual for uneven distribution.";
                    result.addError(oss.str());
                }
            }

            // For MANUAL split mode, validate stage definitions
            if (config.pp_split == PPSplitMode::MANUAL && !config.pp_stage_definitions.empty())
            {
                std::vector<bool> layer_covered(n_layers, false);

                for (const auto &stage : config.pp_stage_definitions)
                {
                    // Check layer range validity
                    if (stage.first_layer < 0 || stage.last_layer >= n_layers)
                    {
                        std::ostringstream oss;
                        oss << "PP stage " << stage.stage_id << " has invalid layer range ["
                            << stage.first_layer << "-" << stage.last_layer << "], model has "
                            << n_layers << " layers (0-" << (n_layers - 1) << ")";
                        result.addError(oss.str());
                        continue;
                    }

                    // Check for overlaps
                    for (int l = stage.first_layer; l <= stage.last_layer; ++l)
                    {
                        if (layer_covered[l])
                        {
                            std::ostringstream oss;
                            oss << "PP stage " << stage.stage_id << " overlaps: layer "
                                << l << " is already assigned to another stage";
                            result.addError(oss.str());
                        }
                        layer_covered[l] = true;
                    }
                }

                // Check for missing layers
                for (int l = 0; l < n_layers; ++l)
                {
                    if (!layer_covered[l])
                    {
                        result.addError("PP stage definitions do not cover layer " +
                                        std::to_string(l));
                    }
                }
            }
        }

        // =========================================================================
        // CPU Layers Validation
        // =========================================================================

        /**
         * @brief Validate CPU layer assignment (independent of PP mode)
         *
         * This runs even without PP enabled since --cpu-layers can be used alone.
         */
        static void validateCPULayers(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            int n_layers = decoderLayerCountExcludingTrailingMTP(model);

            // Validate CPU layers don't exceed total
            if (config.cpu_layers > n_layers)
            {
                std::ostringstream oss;
                oss << "--cpu-layers " << config.cpu_layers << " exceeds model layer count "
                    << n_layers;
                result.addError(oss.str());
            }
        }

        // =========================================================================
        // Named Domain Validation
        // =========================================================================

        /**
         * @brief Validate named domain configurations
         *
         * Named rank-local domains reuse the canonical uneven-query and
         * replicated-KV assignment. Other scopes retain uniform head and
         * proportional-weight divisibility requirements.
         * @param config Authored ordinary and named topology policy.
         * @param model Original complete model geometry.
         * @param result Receives precise assignment or divisibility failures.
         */
        /**
         * @brief Whether @p name holds a dense role of an ExpertOverlay plan.
         * @return True for the continuation, base-model and shared-expert domains.
         */
        static bool isOverlayDenseRole(const MoERoutedExpertPlacementPlan &plan, const std::string &name)
        {
            return name == plan.continuation_domain || name == plan.effectiveBaseModelDomain() ||
                   name == plan.shared_expert_domain;
        }

        /**
         * @brief Whether a named domain owns only routed experts of the installed ExpertOverlay plan.
         * @param config Canonical configuration; installation copies every overlay domain into
         *        domain_definitions.
         * @param name Domain identity.
         * @return True when the plan declares @p name, no dense overlay role uses it and no
         *         pipeline stage names it. Such a tier owns no attention heads or dense weights.
         */
        static bool isExpertOnlyOverlayDomain(const OrchestrationConfig &config, const std::string &name)
        {
            const auto *plan = config.moe_routed_expert_plan.get();
            if (!plan || !plan->usesExpertOverlayAuthority() || isOverlayDenseRole(*plan, name))
                return false;
            if (std::any_of(config.pp_stage_definitions.begin(), config.pp_stage_definitions.end(),
                            [&](const auto &stage) { return stage.domain_name == name; }))
                return false;
            return std::any_of(plan->domains.begin(), plan->domains.end(),
                               [&](const auto &domain) { return domain.name == name; });
        }

        static void validateNamedDomains(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            int n_heads = model.headCount();
            int n_kv_heads = model.headCountKV();

            for (const auto &domain : config.domain_definitions)
            {
                int domain_tp_degree = static_cast<int>(domain.devices.size());
                if (domain_tp_degree == 0)
                {
                    result.addError("Domain '" + domain.name + "' has no physical participants");
                    continue;
                }
                // Head/KV partition rules describe dense attention ownership.
                // An expert-only overlay tier (for example a CPU tier over
                // several NUMA ranks) owns no heads, so applying them rejected
                // valid tiers whose width does not divide the KV heads.
                if (isExpertOnlyOverlayDomain(config, domain.name))
                    continue;
                if (domain.scope == TPScope::RANK_LOCAL)
                {
                    // Named rank-local TP uses the same uneven-query and
                    // replicated-KV assignment as ordinary LocalTP. Uniform
                    // cross-rank divisibility is not its admission contract.
                    auto local = config;
                    local.tp_scope = TPScope::RANK_LOCAL;
                    local.tp_degree = domain_tp_degree;
                    local.tp_weights = domain.weights;
                    local.tp_devices = domain.devices;
                    validateRankLocalTPAssignment(local, model, result,TPPPAssignmentMembership::resolved(domain.devices));
                    continue;
                }

                // Check head divisibility for this domain:
                // - DeepSeek-V4 replicates its single MQA latent and shards query heads by whole wo_a groups.
                // - NemoChonk and DeepSeek-V4.1 MQA replicate their single KV head across TP ranks.
                // - Cross-node GLOBAL CPU TP replicates GQA KV heads via equalSplit
                //   when n_kv_heads < domain_tp_degree and query heads divide evenly.
                const bool all_cpu = std::all_of(
                    domain.devices.begin(), domain.devices.end(),
                    [](const GlobalDeviceAddress &dev) { return dev.isCPU(); });
                if (model.architecture() == "deepseek4" && all_cpu)
                {
                    if (const auto *source = model.ggufDirectory())
                    {
                        try
                        {
                            const DeepSeekV4Config exact(*source);
                            const auto geom = DeepSeekV4MemoryGeometry::fromConfig(exact);
                            (void)DeepSeekV4TensorParallelGeometry::partition(geom, domain_tp_degree);
                        }
                        catch (const std::invalid_argument &error)
                        {
                            result.addError(error.what());
                        }
                    }
                    continue;
                }
                const bool replicated_single_kv = (n_kv_heads == 1 && (model.architecture() == "nemochonk" || model.architecture() == kDeepSeekV41Architecture));
                const bool replicated_global_cpu_gqa =
                    domain.scope == TPScope::GLOBAL && all_cpu &&
                    n_kv_heads > 0 && n_kv_heads < domain_tp_degree &&
                    n_heads > 0 && (n_heads % domain_tp_degree == 0) &&
                    (n_heads % n_kv_heads == 0);
                if (!replicated_single_kv && !replicated_global_cpu_gqa && n_kv_heads % domain_tp_degree != 0)
                {
                    std::ostringstream oss;
                    oss << "Domain '" << domain.name << "' has " << domain_tp_degree
                        << " devices, but model n_kv_heads=" << n_kv_heads
                        << " is not divisible by " << domain_tp_degree;
                    result.addError(oss.str());
                }

                if (n_heads % domain_tp_degree != 0)
                {
                    std::ostringstream oss;
                    oss << "Domain '" << domain.name << "' has " << domain_tp_degree
                        << " devices, but model n_heads=" << n_heads
                        << " is not divisible by " << domain_tp_degree;
                    result.addError(oss.str());
                }

                // Check proportional weights if specified
                if (domain.hasWeights())
                {
                    for (size_t i = 0; i < domain.weights.size(); ++i)
                    {
                        float weight = domain.weights[i];
                        float heads_f = weight * n_heads;
                        int heads_i = static_cast<int>(std::round(heads_f));

                        if (std::abs(heads_f - heads_i) > 0.01f || heads_i < 1)
                        {
                            std::ostringstream oss;
                            oss << "Domain '" << domain.name << "' device " << i
                                << " weight " << weight << " results in " << heads_f
                                << " heads (must be integer >= 1)";
                            result.addError(oss.str());
                        }
                    }
                }
            }
        }

        // =========================================================================
        // Combined TP + PP Validation
        // =========================================================================

        /**
         * @brief Validate combined TP + PP configuration
         *
         * Checks:
         * - Total parallelism doesn't exceed available resources
         * - TP and PP degrees are compatible
         */
        static void validateCombinedTPPP(
            const OrchestrationConfig &config,
            const IModelContext &model,
            TPPPValidationResult &result)
        {
            // With both TP and PP, each PP stage needs TP degree devices
            // Total devices needed = tp_degree * pp_degree
            int total_devices_needed = config.tp_degree * config.pp_degree;

            // Add informational message about combined parallelism
            if (total_devices_needed > 8)
            {
                result.addWarning("Combined TP+PP requires " +
                                  std::to_string(total_devices_needed) + " devices total (" +
                                  std::to_string(config.tp_degree) + " TP × " +
                                  std::to_string(config.pp_degree) + " PP)");
            }

            // Check that layers per PP stage is reasonable
            int n_layers = decoderLayerCountExcludingTrailingMTP(model);
            int layers_per_stage = n_layers / config.pp_degree;
            if (layers_per_stage < 1)
            {
                result.addError("PP degree " + std::to_string(config.pp_degree) +
                                " exceeds layer count " + std::to_string(n_layers) +
                                " - cannot have less than 1 layer per stage");
            }
        }
    };

} // namespace llaminar2
