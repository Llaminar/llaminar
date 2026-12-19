/**
 * @file RuntimeConfig.cpp
 * @brief Out-of-line implementations for RuntimeConfig helpers and defaults.
 *
 * Isolates `<filesystem>`, `<sstream>`, `DebugEnv.h`, `Logger.h`,
 * `CPUFeatures.h`, and `DeviceMoERebalancePolicyShared.h` from the widely
 * included `RuntimeConfig.h` header.
 */

#include "execution/config/RuntimeConfig.h"
#include "execution/moe/DeviceMoERebalancePolicyShared.h"
#include "utils/CPUFeatures.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"

#include <algorithm>
#include <filesystem>
#include <sstream>

namespace llaminar2
{

    std::string defaultPrefixCacheDiskDirectory()
    {
        const char *home = DebugEnv::envValue("HOME");
        if (!home || home[0] == '\0')
            return {};
        return (std::filesystem::path(home) / ".llaminar" / "kvcache").string();
    }

    std::string describeMoEExecutionPolicy(const MoEExecutionPolicy &policy)
    {
        std::ostringstream out;
        out << "dense=" << denseParallelPolicyToString(policy.dense)
            << ",expert_compute="
            << routedExpertComputePolicyToString(policy.routed_compute)
            << ",expert_phase="
            << routedExpertPhasePolicyToString(policy.routed_phase)
            << ",expert_decode_assignment="
            << routedExpertAssignmentPolicyToString(
                   policy.routed_decode_assignment)
            << ",expert_prefill_assignment="
            << routedExpertAssignmentPolicyToString(
                   policy.routed_prefill_assignment);
        return out.str();
    }

    std::string MoEHotExpertCacheConfig::toString() const
    {
        if (kind == Kind::Off)
            return "off";
        if (kind == Kind::Count)
            return std::to_string(count);
        std::ostringstream oss;
        oss << percent << "%";
        return oss.str();
    }

    MoERebalanceRuntimeConfig::MoERebalanceRuntimeConfig()
        : window_size(static_cast<int>(
              moe_rebalance_policy::kDefaultMaintenanceWindowTokens)),
          max_window_size(static_cast<int>(
              moe_rebalance_policy::kDefaultMaintenanceMaxWindowTokens)),
          migration_payoff_horizon_tokens(
              moe_rebalance_policy::kDefaultMigrationPayoffHorizonTokens),
          migration_transfer_slots(
              moe_rebalance_policy::kDefaultMigrationTransferSlots),
          dynamic_imbalance_threshold_per_mille(
              moe_rebalance_policy::kDefaultDynamicImbalanceThresholdPerMille),
          dynamic_min_improvement_per_mille(
              moe_rebalance_policy::kDefaultDynamicMinImprovementPerMille),
          dynamic_max_swaps_per_layer(
              moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer),
          dynamic_max_plan_entries_per_wave(
              moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave),
          dynamic_min_window_activations(
              moe_rebalance_policy::kDefaultDynamicMinWindowActivations),
          device_min_load_spread_improvement_divisor(
              moe_rebalance_policy::kDefaultDeviceMinLoadSpreadImprovementDivisor)
    {
    }

    uint32_t MoERebalanceRuntimeConfig::resolvedMigrationExecutionStreams() const noexcept
    {
        return migration_execution_streams.value_or(
            std::min(
                migration_transfer_slots,
                moe_rebalance_policy::kDefaultMigrationExecutionStreams));
    }

    RuntimeConfig RuntimeConfig::fromOrchestrationConfig(
        int max_seq_len,
        int batch_size,
        const std::string &activation_precision_str,
        const std::string &kv_cache_precision_str,
        FusedAttentionBackend fused_backend,
        RoutedExpertComputePolicy routed_expert_compute_policy,
        MoEHotExpertCacheConfig moe_hot_expert_cache,
        RoutedExpertPrefillRuntimeConfig moe_routed_prefill,
        MoERebalanceRuntimeConfig moe_rebalance,
        PrefixCacheRuntimeConfig prefix_cache,
        MTPRuntimeConfig mtp,
        std::string tp_allreduce_precision_override,
        ImmutableRowTablePolicy ngram_table_policy)
    {
        RuntimeConfig rc;
        rc.attention_setup_request = {debugEnv().attention.qfn_sparse_attention,
                                      debugEnv().attention.qfn_sparse_attention_phase_schedule};
        rc.ngram_lookup_schedule = debugEnv().execution.qfn_ngram_lookup_schedule.value_or(
            ImmutableLookupSchedule::ConsumerScheduled);
        rc.max_seq_len = max_seq_len;
        rc.batch_size = resolveRuntimeBatchSizeForMTP(batch_size, mtp);
        rc.activation_precision = parseActivationPrecision(activation_precision_str);
        rc.kv_cache_precision = parseKVCachePrecision(kv_cache_precision_str);
        rc.tp_allreduce_precision_override = std::move(tp_allreduce_precision_override);
        rc.fused_attention_backend = fused_backend;
        rc.routed_expert_compute_policy = routed_expert_compute_policy;
        rc.moe_hot_expert_cache = moe_hot_expert_cache;
        rc.moe_routed_prefill = moe_routed_prefill;
        rc.moe_rebalance = moe_rebalance;
        rc.prefix_cache = prefix_cache;
        ngram_table_policy.validate();
        rc.ngram_table_policy = ngram_table_policy;
        rc.mtp = mtp;
        return rc;
    }

    ActivationPrecision selectOptimalActivationPrecision(const ComputeDevice &device)
    {
        switch (device.type)
        {
        case ComputeBackendType::CPU:
        {
            if (cpu_supports_amx_bf16())
            {
                LOG_INFO("AUTO activation precision: Detected AMX-BF16 → selecting BF16");
                LOG_INFO("  Expected: 50% memory bandwidth, 1.5-2× throughput vs FP32");
                return ActivationPrecision::BF16;
            }
            if (cpu_supports_avx512_bf16())
            {
                LOG_INFO("AUTO activation precision: Detected AVX512-BF16 → selecting BF16");
                LOG_INFO("  Expected: 50% memory bandwidth, 1.3-1.8× throughput vs FP32");
                return ActivationPrecision::BF16;
            }
            if (cpu_supports_avx512_fp16())
            {
                LOG_INFO("AUTO activation precision: Detected AVX512-FP16 → selecting FP16");
                LOG_INFO("  Expected: 50% memory bandwidth, 1.2-1.6× throughput vs FP32");
                return ActivationPrecision::FP16;
            }

            LOG_INFO("AUTO activation precision: No FP16/BF16 acceleration detected → selecting FP32");
            LOG_INFO("  CPU: " << cpu_vendor());
            LOG_INFO("  AVX512: " << (cpu_supports_avx512() ? "yes" : "no"));
            LOG_INFO("  AVX2: " << (cpu_supports_avx2() ? "yes" : "no"));
            return ActivationPrecision::FP32;
        }

        case ComputeBackendType::GPU_CUDA:
        {
            if (device.supports_bf16)
            {
                LOG_INFO("AUTO activation precision: CUDA device supports BF16 → selecting BF16");
                LOG_INFO("  Device: " << device.name);
                LOG_INFO("  Expected: 50% memory bandwidth, tensor core acceleration");
                return ActivationPrecision::BF16;
            }
            else if (device.supports_fp16)
            {
                LOG_INFO("AUTO activation precision: CUDA device supports FP16 → selecting FP16");
                LOG_INFO("  Device: " << device.name);
                LOG_INFO("  Expected: 50% memory bandwidth, tensor core acceleration");
                return ActivationPrecision::FP16;
            }
            else
            {
                LOG_INFO("AUTO activation precision: CUDA device, no FP16/BF16 → selecting FP32");
                LOG_INFO("  Device: " << device.name);
                return ActivationPrecision::FP32;
            }
        }

        case ComputeBackendType::GPU_ROCM:
        {
            if (device.supports_fp16)
            {
                LOG_INFO("AUTO activation precision: ROCm device supports FP16 → selecting FP16");
                LOG_INFO("  Device: " << device.name);
                LOG_INFO("  Activation storage: FP16; kernel arithmetic is selected per operation");
                return ActivationPrecision::FP16;
            }
            else if (device.supports_bf16)
            {
                LOG_INFO("AUTO activation precision: ROCm device supports BF16 → selecting BF16");
                LOG_INFO("  Device: " << device.name);
                return ActivationPrecision::BF16;
            }
            else
            {
                LOG_INFO("AUTO activation precision: ROCm device, no FP16/BF16 → selecting FP32");
                LOG_INFO("  Device: " << device.name);
                return ActivationPrecision::FP32;
            }
        }

        case ComputeBackendType::GPU_VULKAN:
        {
            LOG_INFO("AUTO activation precision: Vulkan device → selecting FP32 (conservative)");
            LOG_INFO("  Device: " << device.name);
            LOG_INFO("  Note: FP16/BF16 support depends on extensions (not yet detected)");
            return ActivationPrecision::FP32;
        }

        default:
            LOG_WARN("AUTO activation precision: Unknown device type → defaulting to FP32");
            return ActivationPrecision::FP32;
        }
    }

} // namespace llaminar2
