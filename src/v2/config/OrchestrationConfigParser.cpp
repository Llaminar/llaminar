/**
 * @file OrchestrationConfigParser.cpp
 * @brief Implementation of OrchestrationConfigParser
 *
 * Converts CLI and YAML requests into orchestration configuration. Unsupported
 * model activation modes fail at input admission through the same production
 * policy used by configuration validation and parity-matrix discovery.
 * CLI environment publications also refresh the canonical startup snapshot:
 * early logging must not give direct launches different kernel policy from
 * self-launched MPI children that inherit the same options through environ.
 * NUMA intent comes from the parsed address, not its textual width: serialized
 * unknown locality remains unresolved across CLI, YAML and rank-map surfaces.
 * Automatic planning options preserve hard restrictions separately from hints.
 * Both command frontends consume this configuration rather than owning another
 * backend/strategy parser with different accepted values or defaults.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include "OrchestrationConfigParser.h"
#include "execution/moe/DeviceMoERebalancePolicyShared.h"
#include "OrchestrationConfigDocument.h"
#include "OrchestrationStartupPolicy.h"
#include "config/ActivationPrecisionPolicy.h"
#include "config/ExpertTierDefinition.h"
#include "ParallelismTreeParser.h"          // For --topology parsing
#include "execution/config/RuntimeConfig.h" // For parseFusedAttentionBackend
#include "utils/Logger.h"
#include "utils/DebugEnv.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <set>
#include <limits>

namespace llaminar2
{

    // =========================================================================
    // Factory function
    // =========================================================================

    std::unique_ptr<IOrchestrationConfigParser> createOrchestrationConfigParser()
    {
        return std::make_unique<OrchestrationConfigParser>();
    }

    // =========================================================================
    // Helper functions
    // =========================================================================

    namespace
    {
        std::string trim(const std::string &str)
        {
            size_t start = str.find_first_not_of(" \t\n\r");
            if (start == std::string::npos)
                return "";
            size_t end = str.find_last_not_of(" \t\n\r");
            return str.substr(start, end - start + 1);
        }

        std::vector<std::string> split(const std::string &str, char delim)
        {
            std::vector<std::string> parts;
            std::stringstream ss(str);
            std::string part;
            while (std::getline(ss, part, delim))
            {
                std::string trimmed = trim(part);
                if (!trimmed.empty())
                {
                    parts.push_back(trimmed);
                }
            }
            return parts;
        }

        std::string toLower(const std::string &str)
        {
            std::string lower = str;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c)
                           { return std::tolower(c); });
            return lower;
        }

        std::string normalizeToken(const std::string &str)
        {
            std::string normalized = toLower(trim(str));
            std::replace(normalized.begin(), normalized.end(), '-', '_');
            return normalized;
        }

        size_t leadingWhitespace(const std::string &line)
        {
            size_t count = 0;
            while (count < line.size() && (line[count] == ' ' || line[count] == '\t'))
            {
                ++count;
            }
            return count;
        }

        /** @brief Parse the explicit action; the default remains infer-from-placement. */
        OrchestrationPlanningMode parsePlanningMode(const std::string &value)
        {
            if (value == "auto") return OrchestrationPlanningMode::Automatic;
            if (value == "apply") return OrchestrationPlanningMode::Apply;
            throw std::invalid_argument("planning.mode must be auto or apply");
        }

        /** @brief Apply the shared planning section without accepting misspelled hard filters. */
        void applyPlanningYamlKey(OrchestrationConfig &config, const std::string &key, const std::string &value)
        {
            if (key == "mode") config.planning_mode = parsePlanningMode(value);
            else if (key == "only_backends") config.automatic_planning.only_backends = parseOrchestrationBackendList(value);
            else if (key == "only_strategies") config.automatic_planning.only_strategies = parseOrchestrationStrategyList(value);
            else if (key == "pipeline_stage_widths") config.automatic_planning.pipeline_stage_widths = parseAutomaticPipelineStageWidths(value);
            else if (key == "device_counts") config.automatic_planning.device_counts = parseAutomaticDeviceCounts(value);
            else if (key == "hosts") config.automatic_planning.host_participation = parseAutomaticHostParticipation(value);
            else if (key == "workload") config.automatic_planning.workload = parseOrchestrationPlanningWorkload(value);
            else if (key == "prefer_backend") config.automatic_planning.prefer_backend = parseOrchestrationComputeBackend(value);
            else if (key == "prefer_strategy") config.automatic_planning.prefer_strategy = parseOrchestrationStrategy(value);
            else throw std::invalid_argument("Unknown planning option: " + key);
        }

        std::string stripOuterQuotes(std::string value)
        {
            value = trim(value);
            if (value.size() >= 2 &&
                ((value.front() == '"' && value.back() == '"') ||
                 (value.front() == '\'' && value.back() == '\'')))
            {
                value = value.substr(1, value.size() - 2);
            }
            return value;
        }

        bool parseBoolValue(const std::string &value)
        {
            const std::string normalized = normalizeToken(value);
            if (normalized == "true" || normalized == "1" || normalized == "yes" || normalized == "on")
                return true;
            if (normalized == "false" || normalized == "0" || normalized == "no" || normalized == "off")
                return false;
            throw std::invalid_argument("Invalid boolean value: '" + value + "'");
        }

        size_t parseNonNegativeSizeTValue(const std::string &value, const std::string &option_name)
        {
            const std::string trimmed_value = trim(value);
            if (trimmed_value.empty() || trimmed_value.front() == '-')
            {
                throw std::invalid_argument(option_name + " must be a non-negative integer");
            }

            size_t parsed_chars = 0;
            unsigned long long parsed = 0;
            try
            {
                parsed = std::stoull(trimmed_value, &parsed_chars);
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument("Invalid value for " + option_name + ": '" + value + "'");
            }

            if (parsed_chars != trimmed_value.size())
            {
                throw std::invalid_argument("Invalid value for " + option_name + ": '" + value + "'");
            }
            if (parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max()))
            {
                throw std::invalid_argument(option_name + " is too large");
            }
            return static_cast<size_t>(parsed);
        }

        uint64_t parseNonNegativeUint64Value(const std::string &value, const std::string &option_name)
        {
            const std::string trimmed_value = trim(value);
            if (trimmed_value.empty() || trimmed_value.front() == '-')
            {
                throw std::invalid_argument(option_name + " must be a non-negative integer");
            }

            size_t parsed_chars = 0;
            unsigned long long parsed = 0;
            try
            {
                parsed = std::stoull(trimmed_value, &parsed_chars);
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument("Invalid value for " + option_name + ": '" + value + "'");
            }
            if (parsed_chars != trimmed_value.size())
            {
                throw std::invalid_argument("Invalid value for " + option_name + ": '" + value + "'");
            }
            return static_cast<uint64_t>(parsed);
        }

        /** @brief Parse a strictly positive unsigned 64-bit policy value. */
        uint64_t parsePositiveUint64Value(
            const std::string &value,
            const std::string &option_name)
        {
            const uint64_t parsed =
                parseNonNegativeUint64Value(value, option_name);
            if (parsed == 0u)
            {
                throw std::invalid_argument(
                    option_name + " must be greater than zero");
            }
            return parsed;
        }

        uint32_t parseNonNegativeUint32Value(const std::string &value, const std::string &option_name)
        {
            const uint64_t parsed = parseNonNegativeUint64Value(value, option_name);
            if (parsed > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
            {
                throw std::invalid_argument(option_name + " is too large");
            }
            return static_cast<uint32_t>(parsed);
        }

        uint32_t parsePositiveUint32Value(const std::string &value, const std::string &option_name)
        {
            const uint32_t parsed = parseNonNegativeUint32Value(value, option_name);
            if (parsed == 0u)
            {
                throw std::invalid_argument(option_name + " must be greater than zero");
            }
            return parsed;
        }

        /**
         * @brief Parse a non-negative signed integer without accepting truncation.
         * @param value User-provided decimal value.
         * @param option_name Human-readable option name used in diagnostics.
         * @return Parsed value in the range `[0, INT_MAX]`.
         * @throws std::invalid_argument If the value is negative, malformed, or
         *         cannot be represented by `int`.
         */
        int parseNonNegativeIntValue(const std::string &value, const std::string &option_name)
        {
            const uint64_t parsed = parseNonNegativeUint64Value(value, option_name);
            if (parsed > static_cast<uint64_t>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument(option_name + " is too large");
            }
            return static_cast<int>(parsed);
        }

        /** @brief Parse a strictly positive signed integer policy value. */
        int parsePositiveIntValue(
            const std::string &value,
            const std::string &option_name)
        {
            const int parsed = parseNonNegativeIntValue(value, option_name);
            if (parsed == 0)
            {
                throw std::invalid_argument(
                    option_name + " must be greater than zero");
            }
            return parsed;
        }

        size_t parseMegabytesToBytes(const std::string &value, const std::string &option_name)
        {
            constexpr size_t MiB = 1024ull * 1024ull;
            const size_t megabytes = parseNonNegativeSizeTValue(value, option_name);
            if (megabytes > std::numeric_limits<size_t>::max() / MiB)
            {
                throw std::invalid_argument(option_name + " is too large");
            }
            return megabytes * MiB;
        }

        RoutedExpertComputePolicy parseRoutedExpertComputePolicyValue(const std::string &value)
        {
            auto parsed = parseRoutedExpertComputePolicy(value);
            if (!parsed)
            {
                throw std::invalid_argument(
                    "Invalid routed-expert compute policy: '" + value +
                    "' (valid: auto, replicated, apportioned, tensor-sharded, gate-up-owned-down-columns)");
            }
            return *parsed;
        }

        RoutedExpertOwnerOrder parseRoutedExpertOwnerOrderValue(
            const std::string &value)
        {
            auto parsed = parseRoutedExpertOwnerOrder(value);
            if (!parsed)
            {
                throw std::invalid_argument(
                    "Invalid routed-expert owner order: '" + value +
                    "' (valid: ordinal, random)");
            }
            return *parsed;
        }

        void applyRoutedExpertOwnerOrder(
            OrchestrationConfig &config,
            const std::string &value)
        {
            config.routed_expert_owner_order =
                parseRoutedExpertOwnerOrderValue(value);
            if (config.moe_routed_expert_plan)
            {
                config.moe_routed_expert_plan->owner_order =
                    config.routed_expert_owner_order;
            }
        }

        DenseParallelPolicy parseDenseParallelPolicyValue(const std::string &value)
        {
            auto parsed = parseDenseParallelPolicy(value);
            if (!parsed)
            {
                throw std::invalid_argument(
                    "Invalid MoE dense parallel policy: '" + value +
                    "' (valid: replicated, tensor-parallel, tensor-parallel-decode-mirrored-embedding, prefill-tensor-parallel-decode-replicated)");
            }
            return *parsed;
        }

        MoERebalanceRuntimeMode parseMoERebalanceModeValue(const std::string &value)
        {
            auto parsed = parseMoERebalanceRuntimeMode(value);
            if (!parsed)
            {
                throw std::invalid_argument(
                    "Invalid routed-expert residency maintenance mode: '" +
                    value + "' (valid: off, observe, dynamic)");
            }
            return *parsed;
        }

        MoEHotExpertCacheConfig parseMoEHotExpertCacheValue(const std::string &value)
        {
            const std::string normalized = normalizeToken(value);
            MoEHotExpertCacheConfig config;

            if (normalized == "off" || normalized == "disabled" || normalized == "none" || normalized == "false")
            {
                config.kind = MoEHotExpertCacheConfig::Kind::Off;
                config.count = 0;
                config.percent = 0.0f;
                return config;
            }

            std::string trimmed_value = trim(value);
            if (!trimmed_value.empty() && trimmed_value.back() == '%')
            {
                const std::string number = trim(trimmed_value.substr(0, trimmed_value.size() - 1));
                try
                {
                    config.kind = MoEHotExpertCacheConfig::Kind::Percent;
                    config.percent = std::stof(number);
                }
                catch (const std::exception &)
                {
                    throw std::invalid_argument("Invalid percent value for --moe-hot-expert-cache: '" + value + "'");
                }
                if (config.percent < 0.0f || config.percent > 100.0f)
                {
                    throw std::invalid_argument("--moe-hot-expert-cache percent must be in [0, 100], got '" + value + "'");
                }
                return config;
            }

            try
            {
                config.kind = MoEHotExpertCacheConfig::Kind::Count;
                config.count = std::stoi(trimmed_value);
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument(
                    "Invalid value for --moe-hot-expert-cache: '" + value +
                    "' (expected count, percent like 10%, or off)");
            }
            if (config.count < 0)
            {
                throw std::invalid_argument("--moe-hot-expert-cache count must be >= 0");
            }
            return config;
        }

        void applyMoEYamlKey(OrchestrationConfig &config,
                             const std::string &key,
                             const std::string &value)
        {
            const std::string normalized_key = normalizeToken(key);
            if (normalized_key == "expert_mode")
            {
                throw std::invalid_argument(
                    "Obsolete MoE YAML key 'expert_mode'; use "
                    "'routed_expert_compute_policy' with replicated, "
                    "apportioned, or tensor-sharded");
            }
            if (normalized_key == "routed_expert_compute_policy")
            {
                config.routed_expert_compute_policy = parseRoutedExpertComputePolicyValue(value);
            }
            else if (normalized_key == "routed_expert_owner_order")
            {
                applyRoutedExpertOwnerOrder(config, value);
            }
            else if (normalized_key == "hot_expert_cache")
            {
                config.moe_hot_expert_cache = parseMoEHotExpertCacheValue(value);
            }
            else if (normalized_key == "residency_maintenance")
            {
                config.moe_rebalance.mode = parseMoERebalanceModeValue(value);
            }
            else if (normalized_key == "residency_maintenance_window")
            {
                config.moe_rebalance.window_size = std::stoi(value);
            }
            else if (normalized_key == "residency_maintenance_max_window")
            {
                config.moe_rebalance.max_window_size = std::stoi(value);
            }
            else if (normalized_key == "residency_maintenance_window_growth")
            {
                config.moe_rebalance.window_growth_factor = std::stof(value);
            }
            else if (normalized_key == "migration_payoff_horizon_tokens")
            {
                config.moe_rebalance.migration_payoff_horizon_tokens =
                    parseNonNegativeUint64Value(
                        value,
                        "moe.migration_payoff_horizon_tokens");
            }
            else if (normalized_key == "migration_transfer_slots")
            {
                config.moe_rebalance.migration_transfer_slots =
                    parsePositiveUint32Value(
                        value,
                        "moe.migration_transfer_slots");
            }
            else if (normalized_key == "migration_execution_streams")
            {
                config.moe_rebalance.migration_execution_streams =
                    parsePositiveUint32Value(
                        value,
                        "moe.migration_execution_streams");
            }
            else if (normalized_key == "migration_cycles_per_wave")
            {
                config.moe_rebalance.migration_cycles_per_wave =
                    parsePositiveUint32Value(
                        value,
                        "moe.migration_cycles_per_wave");
            }
            else if (normalized_key ==
                     "routed_prefill_assignment_window_tokens")
            {
                config.moe_routed_prefill.assignment_window_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe.routed_prefill_assignment_window_tokens");
            }
            else if (normalized_key == "overlay_prefill_segment_rows")
            {
                config.moe_routed_prefill.overlay_segment_rows =
                    parsePositiveIntValue(
                        value,
                        "moe.overlay_prefill_segment_rows");
            }
            else if (normalized_key ==
                     "routed_prefill_least_loaded_min_routed_rows")
            {
                config.moe_routed_prefill.least_loaded_min_routed_rows =
                    parseNonNegativeUint64Value(
                        value,
                        "moe.routed_prefill_least_loaded_min_routed_rows");
            }
            else if (normalized_key == "routed_prefill_llep_alpha_numerator")
            {
                config.moe_routed_prefill.llep_alpha_numerator =
                    parsePositiveUint32Value(
                        value,
                        "moe.routed_prefill_llep_alpha_numerator");
            }
            else if (normalized_key == "routed_prefill_llep_alpha_denominator")
            {
                config.moe_routed_prefill.llep_alpha_denominator =
                    parsePositiveUint32Value(
                        value,
                        "moe.routed_prefill_llep_alpha_denominator");
            }
            else if (normalized_key == "routed_prefill_llep_lambda_numerator")
            {
                config.moe_routed_prefill.llep_lambda_numerator =
                    parsePositiveUint32Value(
                        value,
                        "moe.routed_prefill_llep_lambda_numerator");
            }
            else if (normalized_key == "routed_prefill_llep_lambda_denominator")
            {
                config.moe_routed_prefill.llep_lambda_denominator =
                    parsePositiveUint32Value(
                        value,
                        "moe.routed_prefill_llep_lambda_denominator");
            }
            else if (normalized_key == "routed_prefill_llep_enable_balanced_skip")
            {
                config.moe_routed_prefill.llep_enable_balanced_skip =
                    parseBoolValue(value);
            }
            else if (normalized_key == "dynamic_imbalance_threshold_permille")
            {
                config.moe_rebalance.dynamic_imbalance_threshold_per_mille =
                    parseNonNegativeUint32Value(value, "moe.dynamic_imbalance_threshold_permille");
            }
            else if (normalized_key == "dynamic_min_improvement_permille")
            {
                config.moe_rebalance.dynamic_min_improvement_per_mille =
                    parseNonNegativeUint32Value(value, "moe.dynamic_min_improvement_permille");
            }
            else if (normalized_key == "dynamic_max_swaps_per_layer")
            {
                config.moe_rebalance.dynamic_max_swaps_per_layer =
                    parseNonNegativeUint32Value(value, "moe.dynamic_max_swaps_per_layer");
            }
            else if (normalized_key == "dynamic_max_plan_entries_per_wave")
            {
                config.moe_rebalance.dynamic_max_plan_entries_per_wave =
                    parseNonNegativeUint32Value(value, "moe.dynamic_max_plan_entries_per_wave");
            }
            else if (normalized_key == "dynamic_min_window_activations")
            {
                config.moe_rebalance.dynamic_min_window_activations =
                    parseNonNegativeUint64Value(value, "moe.dynamic_min_window_activations");
            }
            else if (normalized_key == "device_rebalance_maintenance_slack_tokens")
            {
                config.moe_rebalance.device_maintenance_slack_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe.device_rebalance_maintenance_slack_tokens");
            }
            else if (normalized_key == "device_rebalance_min_maintenance_period_tokens")
            {
                config.moe_rebalance.device_min_maintenance_period_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe.device_rebalance_min_maintenance_period_tokens");
            }
            else if (normalized_key == "device_rebalance_initial_maintenance_period_tokens")
            {
                config.moe_rebalance.device_initial_maintenance_period_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe.device_rebalance_initial_maintenance_period_tokens");
            }
            else if (normalized_key == "device_min_load_spread_improvement")
            {
                config.moe_rebalance.device_min_load_spread_improvement =
                    parseNonNegativeUint32Value(value, "moe.device_min_load_spread_improvement");
            }
            else if (normalized_key == "device_min_load_spread_improvement_divisor")
            {
                config.moe_rebalance.device_min_load_spread_improvement_divisor =
                    parseNonNegativeUint32Value(value, "moe.device_min_load_spread_improvement_divisor");
            }
            else if (normalized_key == "device_min_wave_spread_improvement_per_payload_slot")
            {
                config.moe_rebalance.device_min_wave_spread_improvement_per_payload_slot =
                    parseNonNegativeUint32Value(
                        value,
                        "moe.device_min_wave_spread_improvement_per_payload_slot");
            }
            else if (normalized_key ==
                     "device_min_foreign_rows_per_critical_path_payload_slot")
            {
                config.moe_rebalance
                    .device_min_foreign_rows_per_critical_path_payload_slot =
                    parseNonNegativeUint32Value(
                        value,
                        "moe.device_min_foreign_rows_per_critical_path_payload_slot");
            }
            else if (normalized_key == "device_min_router_spread_improvement_per_payload_slot")
            {
                config.moe_rebalance.device_min_router_spread_improvement_per_payload_slot =
                    parseNonNegativeUint32Value(
                        value,
                        "moe.device_min_router_spread_improvement_per_payload_slot");
            }
            else if (normalized_key == "device_max_post_wave_load_spread_permille")
            {
                config.moe_rebalance.device_max_post_wave_load_spread_per_mille =
                    parseNonNegativeUint32Value(value, "moe.device_max_post_wave_load_spread_permille");
            }
            else if (normalized_key == "release_raw_expert_weights")
            {
                config.moe_rebalance.release_raw_expert_weights = parseBoolValue(value);
            }
            else if (normalized_key == "startup_seeding_mode" || normalized_key == "startup_seeding")
            {
                const auto parsed = parseMoERoutedExpertStartupSeedingMode(value);
                if (!parsed)
                {
                    throw std::invalid_argument(
                        "Invalid moe.startup_seeding_mode: '" + value +
                        "' (valid: balanced-domain-union, pooled-weighted-mixture, off)");
                }
                if (!config.moe_startup_seeding)
                    config.moe_startup_seeding.emplace();
                config.moe_startup_seeding->mode = *parsed;
            }
            else if (normalized_key == "routing_prior_path" || normalized_key == "routing_prior")
            {
                if (!config.moe_startup_seeding)
                    config.moe_startup_seeding.emplace();
                config.moe_startup_seeding->prior_path = value;
            }
            else if (normalized_key == "routing_prior_export_path" || normalized_key == "routing_prior_export")
            {
                if (!config.moe_startup_seeding)
                    config.moe_startup_seeding.emplace();
                config.moe_startup_seeding->export_prior_path = value;
            }
            else if (normalized_key == "routing_prior_domain_name" || normalized_key == "routing_prior_domain")
            {
                if (!config.moe_startup_seeding)
                    config.moe_startup_seeding.emplace();
                config.moe_startup_seeding->export_domain_name = value;
            }
            else if (normalized_key == "routing_prior_domain_weight")
            {
                double parsed_weight = 0.0;
                try
                {
                    size_t pos = 0;
                    parsed_weight = std::stod(value, &pos);
                    if (pos != value.size())
                        throw std::invalid_argument("trailing characters");
                }
                catch (const std::exception &)
                {
                    throw std::invalid_argument(
                        "Invalid moe.routing_prior_domain_weight: '" + value +
                        "' (expected positive finite number)");
                }
                if (!std::isfinite(parsed_weight) || parsed_weight <= 0.0)
                {
                    throw std::invalid_argument(
                        "moe.routing_prior_domain_weight must be positive and finite");
                }
                if (!config.moe_startup_seeding)
                    config.moe_startup_seeding.emplace();
                config.moe_startup_seeding->export_domain_weight = parsed_weight;
            }
            else if (normalized_key == "routing_prior_export_interval_seconds")
            {
                double parsed_interval = 0.0;
                try
                {
                    size_t pos = 0;
                    parsed_interval = std::stod(value, &pos);
                    if (pos != value.size())
                        throw std::invalid_argument("trailing characters");
                }
                catch (const std::exception &)
                {
                    throw std::invalid_argument(
                        "Invalid moe.routing_prior_export_interval_seconds: '" + value +
                        "' (expected non-negative finite number)");
                }
                if (!std::isfinite(parsed_interval) || parsed_interval < 0.0)
                {
                    throw std::invalid_argument(
                        "moe.routing_prior_export_interval_seconds must be finite and non-negative");
                }
                if (!config.moe_startup_seeding)
                    config.moe_startup_seeding.emplace();
                config.moe_startup_seeding->export_interval_seconds = parsed_interval;
            }
        }

        /** @brief Parse setup preference; automatic selection remains exclusively in PMA planning. */
        ImmutableRowStoragePreference parseNgramStorage(const std::string &value)
        {
            if (value == "auto") return ImmutableRowStoragePreference::Automatic;
            if (value == "vram") return ImmutableRowStoragePreference::VRAM;
            if (value == "ram") return ImmutableRowStoragePreference::RAM;
            if (value == "mmap") return ImmutableRowStoragePreference::MemoryMapped;
            if (value == "host-adaptive-ram-ssd") return ImmutableRowStoragePreference::HostAdaptiveRAMSSD;
            if (value == "gpu-adaptive-vram-ram-ssd") return ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD;
            throw std::invalid_argument("ngram storage requires auto, vram, ram, mmap, host-adaptive-ram-ssd or gpu-adaptive-vram-ram-ssd, got '" + value + "'");
        }

        /** @return Exact explicit distribution, without mode inference or topology substitution. */
        ImmutableRowTableDistribution parseNgramDistribution(const std::string &value)
        {
            if(value=="replicated")return ImmutableRowTableDistribution::Replicated;
            if(value=="fixed-head-sharded")return ImmutableRowTableDistribution::FixedHeadSharded;
            throw std::invalid_argument("ngram distribution requires replicated or fixed-head-sharded");
        }
        /** @brief Carry YAML row-store policy through the same typed fields as public CLI. */
        void applyNgramYamlKey(OrchestrationConfig &config, const std::string &key,
                              const std::string &value)
        {
            if (key == "distribution") config.ngram_table_policy.distribution = parseNgramDistribution(value);
            else if (key == "storage") config.ngram_table_policy.storage = parseNgramStorage(value);
            else if (key == "mmap_window_bytes")
                config.ngram_table_policy.window_bytes = parseNonNegativeSizeTValue(value, "ngram.mmap_window_bytes");
            else if (key == "mmap_window_count")
                config.ngram_table_policy.window_count = parseNonNegativeSizeTValue(value, "ngram.mmap_window_count");
            else if (key == "ram_cache_max_rows")
                config.ngram_table_policy.host_adaptive.maximum_cache_rows = parseNonNegativeSizeTValue(value, "ngram.ram_cache_max_rows");
            else if (key == "ram_cache_bytes")
                config.ngram_table_policy.host_adaptive.cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "ngram.ram_cache_bytes");
            else if (key == "aging_accesses")
                config.ngram_table_policy.host_adaptive.policy.aging_accesses = parseNonNegativeSizeTValue(value, "ngram.aging_accesses");
            else if (key == "protected_numerator")
                config.ngram_table_policy.host_adaptive.policy.protected_numerator = parseNonNegativeUint32Value(value, "ngram.protected_numerator");
            else if (key == "protected_denominator")
                config.ngram_table_policy.host_adaptive.policy.protected_denominator = parseNonNegativeUint32Value(value, "ngram.protected_denominator");
            else if (key == "local_cache_max_rows")
            {
                auto& local = config.ngram_table_policy.gpu_adaptive.local_hot_cache;
                if (!local) local.emplace();
                local->maximum_cache_rows = parseNonNegativeSizeTValue(value, "ngram.local_cache_max_rows");
            }
            else if (key == "local_cache_bytes")
            {
                auto& local = config.ngram_table_policy.gpu_adaptive.local_hot_cache;
                if (!local) local.emplace();
                local->cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "ngram.local_cache_bytes");
            }
            else if (key == "local_cache_aging_accesses")
            {
                auto& local = config.ngram_table_policy.gpu_adaptive.local_hot_cache;
                if (!local) local.emplace();
                local->policy.aging_accesses = parseNonNegativeSizeTValue(value, "ngram.local_cache_aging_accesses");
            }
            else if (key == "local_cache_protected_numerator")
            {
                auto& local = config.ngram_table_policy.gpu_adaptive.local_hot_cache;
                if (!local) local.emplace();
                local->policy.protected_numerator = parseNonNegativeUint32Value(value, "ngram.local_cache_protected_numerator");
            }
            else if (key == "local_cache_protected_denominator")
            {
                auto& local = config.ngram_table_policy.gpu_adaptive.local_hot_cache;
                if (!local) local.emplace();
                local->policy.protected_denominator = parseNonNegativeUint32Value(value, "ngram.local_cache_protected_denominator");
            }
            else if (key == "gpu_cache_placement")
                config.ngram_table_policy.gpu_adaptive.placement = parseAdaptiveGPUCachePlacement(value);
            else if (key == "gpu_cache_max_rows")
                config.ngram_table_policy.gpu_adaptive.maximum_gpu_cache_rows = parseNonNegativeSizeTValue(value, "ngram.gpu_cache_max_rows");
            else if (key == "gpu_cache_bytes")
                config.ngram_table_policy.gpu_adaptive.gpu_cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "ngram.gpu_cache_bytes");
            else if (key == "gpu_aging_accesses")
                config.ngram_table_policy.gpu_adaptive.gpu_policy.aging_accesses = parseNonNegativeSizeTValue(value, "ngram.gpu_aging_accesses");
            else if (key == "gpu_protected_numerator")
                config.ngram_table_policy.gpu_adaptive.gpu_policy.protected_numerator = parseNonNegativeUint32Value(value, "ngram.gpu_protected_numerator");
            else if (key == "gpu_protected_denominator")
                config.ngram_table_policy.gpu_adaptive.gpu_policy.protected_denominator = parseNonNegativeUint32Value(value, "ngram.gpu_protected_denominator");
            else if (key == "source_backing")
                config.ngram_table_policy.gpu_adaptive.source_backing = value=="ssd"?AdaptiveImmutableRowBacking::SSD:value=="ram"?AdaptiveImmutableRowBacking::RAM:throw std::invalid_argument("ngram.source_backing requires ssd or ram");
            else if (key == "source_cache_max_rows")
                config.ngram_table_policy.gpu_adaptive.host.maximum_cache_rows = parseNonNegativeSizeTValue(value, "ngram.source_cache_max_rows");
            else if (key == "source_cache_bytes")
                config.ngram_table_policy.gpu_adaptive.host.cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "ngram.source_cache_bytes");
            else if (key == "source_aging_accesses")
                config.ngram_table_policy.gpu_adaptive.host.policy.aging_accesses = parseNonNegativeSizeTValue(value, "ngram.source_aging_accesses");
            else if (key == "source_protected_numerator")
                config.ngram_table_policy.gpu_adaptive.host.policy.protected_numerator = parseNonNegativeUint32Value(value, "ngram.source_protected_numerator");
            else if (key == "source_protected_denominator")
                config.ngram_table_policy.gpu_adaptive.host.policy.protected_denominator = parseNonNegativeUint32Value(value, "ngram.source_protected_denominator");
            else throw std::invalid_argument("unknown ngram storage field '" + key + "'");
        }

        void applyPrefixCacheYamlKey(OrchestrationConfig &config,
                                     const std::string &key,
                                     const std::string &value)
        {
            if (key == "enabled" || key == "prefix_cache")
            {
                config.prefix_cache.enabled = parseBoolValue(value);
            }
            else if (key == "storage" || key == "storage_mode")
            {
                auto parsed = parsePrefixCacheStorageMode(value);
                if (!parsed)
                    throw std::invalid_argument("Invalid prefix_cache storage: '" + value + "'");
                config.prefix_cache.storage_mode = *parsed;
            }
            else if (key == "block_size")
            {
                config.prefix_cache.block_size = std::stoi(value);
                if (config.prefix_cache.block_size <= 0)
                    throw std::invalid_argument("prefix_cache block_size must be > 0");
            }
            else if (key == "ram_budget_mb")
            {
                config.prefix_cache.ram_budget_bytes = parseMegabytesToBytes(value, "prefix_cache.ram_budget_mb");
                config.prefix_cache.ram_budget_authored = true;
            }
            else if (key == "vram_budget_mb" || key == "device_budget_mb")
            {
                config.prefix_cache.device_budget_bytes = parseMegabytesToBytes(value, "prefix_cache.vram_budget_mb");
            }
            else if (key == "disk_budget_mb")
            {
                config.prefix_cache.disk_budget_bytes = parseMegabytesToBytes(value, "prefix_cache.disk_budget_mb");
            }
            else if (key == "disk_dir")
            {
                config.prefix_cache.disk_dir = value;
            }
            else if (key == "terminal_state")
            {
                auto parsed = parsePrefixCacheTerminalStateMode(value);
                if (!parsed)
                    throw std::invalid_argument("Invalid prefix_cache terminal_state: '" + value + "'");
                config.prefix_cache.terminal_state = *parsed;
            }
            else if (key == "moe_policy")
            {
                auto parsed = parsePrefixCacheMoEPolicy(value);
                if (!parsed)
                    throw std::invalid_argument("Invalid prefix_cache moe_policy: '" + value + "'");
                config.prefix_cache.moe_policy = *parsed;
            }
        }

        void applyMTPYamlKey(OrchestrationConfig &config,
                             const std::string &key,
                             const std::string &value)
        {
            if (key == "model")
            {
                config.shared_predictor.emplace(value);
            }
            else if (key == "enabled" || key == "mtp")
            {
                config.mtp_activation_policy = value == "auto"
                    ? MTPActivationPolicy::Automatic
                    : (parseBoolValue(value) ? MTPActivationPolicy::Enabled : MTPActivationPolicy::Disabled);
                config.mtp.enabled = config.mtp_activation_policy == MTPActivationPolicy::Enabled;
            }
            else if (key == "draft_tokens")
            {
                config.mtp.draft_tokens = std::stoi(value);
                if (config.mtp.draft_tokens <= 0)
                    throw std::invalid_argument("mtp draft_tokens must be > 0");
            }
            else if (key == "graph_capacity_draft_tokens")
            {
                config.mtp.graph_capacity_draft_tokens = std::stoi(value);
                if (config.mtp.graph_capacity_draft_tokens < 0)
                {
                    throw std::invalid_argument(
                        "mtp graph_capacity_draft_tokens must be >= 0");
                }
            }
            else if (key == "max_request_batch")
                throw std::invalid_argument("YAML key mtp.max_request_batch was removed: use parallel");
            else if (key == "verify_mode")
            {
                auto parsed = parseMTPVerifyMode(value);
                if (!parsed)
                    throw std::invalid_argument("Invalid mtp verify_mode: '" + value + "'");
                config.mtp.verify_mode = *parsed;
            }
            else if (key == "sidecar_dense_policy")
            {
                auto parsed = parseMTPSidecarDensePolicy(value);
                if (!parsed)
                {
                    throw std::invalid_argument(
                        "Invalid mtp sidecar_dense_policy: '" + value +
                        "' (valid: auto, tensor-parallel, replicated-per-participant)");
                }
                config.mtp.sidecar_dense_policy = *parsed;
            }
            else if (key == "terminal_head_policy")
            {
                auto parsed = parseMTPTerminalHeadPolicy(value);
                if (!parsed)
                {
                    throw std::invalid_argument(
                        "Invalid mtp terminal_head_policy: '" + value +
                        "' (valid: auto, vocabulary-sharded, mirrored-full-vocabulary)");
                }
                config.mtp.terminal_head_policy = *parsed;
            }
            else if (key == "require_terminal_hidden_for_full_hit")
            {
                config.mtp.require_terminal_hidden_for_full_hit = parseBoolValue(value);
            }
            else if (key == "depth_policy")
            {
                auto parsed = parseMTPDepthPolicyMode(value);
                if (!parsed)
                    throw std::invalid_argument("Invalid mtp depth_policy: '" + value + "'");
                config.mtp.depth_policy.mode = *parsed;
            }
            else if (key == "min_draft_tokens")
            {
                config.mtp.depth_policy.min_depth = std::stoi(value);
                if (config.mtp.depth_policy.min_depth < 0)
                    throw std::invalid_argument("mtp min_draft_tokens must be >= 0");
            }
            else if (key == "max_draft_tokens")
            {
                config.mtp.depth_policy.max_depth = std::stoi(value);
                if (config.mtp.depth_policy.max_depth <= 0)
                    throw std::invalid_argument("mtp max_draft_tokens must be > 0");
            }
            else if (key == "initial_draft_tokens")
            {
                config.mtp.depth_policy.initial_depth = std::stoi(value);
                if (config.mtp.depth_policy.initial_depth < 0)
                    throw std::invalid_argument("mtp initial_draft_tokens must be >= 0");
            }
            else if (key == "depth_window")
            {
                config.mtp.depth_policy.window_size = std::stoi(value);
                if (config.mtp.depth_policy.window_size <= 0)
                    throw std::invalid_argument("mtp depth_window must be > 0");
            }
            else if (key == "depth_min_samples")
            {
                config.mtp.depth_policy.min_samples = std::stoi(value);
                if (config.mtp.depth_policy.min_samples <= 0)
                    throw std::invalid_argument("mtp depth_min_samples must be > 0");
            }
            else if (key == "depth_cooldown")
            {
                config.mtp.depth_policy.cooldown_steps = std::stoi(value);
                if (config.mtp.depth_policy.cooldown_steps < 0)
                    throw std::invalid_argument("mtp depth_cooldown must be >= 0");
            }
            else if (key == "depth_promote_windows")
            {
                config.mtp.depth_policy.promote_consecutive_windows = std::stoi(value);
                if (config.mtp.depth_policy.promote_consecutive_windows <= 0)
                    throw std::invalid_argument("mtp depth_promote_windows must be > 0");
            }
            else if (key == "depth_generated_policy")
            {
                config.mtp.depth_policy.use_generated_policy = parseBoolValue(value);
            }
            else if (key == "depth_promote_full_accept")
            {
                config.mtp.depth_policy.promote_full_accept_rate = std::stod(value);
            }
            else if (key == "depth_demote_zero_accept")
            {
                config.mtp.depth_policy.demote_zero_accept_rate = parseMTPZeroAcceptDemotionRate(value);
            }
            else if (key == "depth_demote_acceptance")
            {
                config.mtp.depth_policy.demote_acceptance_rate = std::stod(value);
            }
            else if (key == "draft_diet")
            {
                const auto parsed = parseMTPDraftDietMode(value);
                if (!parsed)
                    throw std::invalid_argument("Invalid mtp.draft_diet: '" + value + "' (valid: full, auto, custom)");
                if (!config.mtp_draft_diet)
                    config.mtp_draft_diet.emplace();
                config.mtp_draft_diet->mode = *parsed;
            }
            else if (key == "draft_head")
            {
                int implied_shortlist = 0;
                const auto parsed = parseMTPDraftHeadMode(value, &implied_shortlist);
                if (!parsed)
                    throw std::invalid_argument("Invalid mtp.draft_head: '" + value + "' (valid: native, unrefined-q4, shortlist32k, shortlist64k, shortlist16k)");
                if (!config.mtp_draft_diet)
                    config.mtp_draft_diet.emplace();
                if (config.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                    config.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                config.mtp_draft_diet->head_mode = *parsed;
                if (implied_shortlist > 0)
                    config.mtp_draft_diet->shortlist_size = implied_shortlist;
            }
            else if (key == "draft_q4_predictor")
            {
                if (!config.mtp_draft_diet)
                    config.mtp_draft_diet.emplace();
                if (config.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                    config.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                config.mtp_draft_diet->repack_predictor_q4_0 = parseBoolValue(value);
            }
            else if (key == "draft_top_k")
            {
                const int k = std::stoi(value);
                if (k < 0 || k > kMaxMTPDraftPredictorTopK)
                    throw std::invalid_argument("mtp.draft_top_k must be in [0, 16]");
                if (!config.mtp_draft_diet)
                    config.mtp_draft_diet.emplace();
                if (config.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                    config.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                config.mtp_draft_diet->predictor_top_k = k;
            }
            else if (key == "draft_shortlist_size")
            {
                const int sz = std::stoi(value);
                if (sz < kMinMTPDraftShortlistSize)
                    throw std::invalid_argument("mtp.draft_shortlist_size must be >= 1024");
                if (!config.mtp_draft_diet)
                    config.mtp_draft_diet.emplace();
                if (config.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                    config.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                config.mtp_draft_diet->shortlist_size = sz;
            }
            else if (key == "draft_include_prompt_tokens")
            {
                if (!config.mtp_draft_diet)
                    config.mtp_draft_diet.emplace();
                if (config.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                    config.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                config.mtp_draft_diet->include_prompt_tokens = parseBoolValue(value);
            }
            else
            {
                throw std::invalid_argument("Unknown mtp option: '" + key + "'");
            }
        }

        std::shared_ptr<MoERoutedExpertPlacementPlan> ensureMoERoutedExpertPlacementPlan(OrchestrationConfig &config)
        {
            if (!config.moe_routed_expert_plan)
            {
                config.moe_routed_expert_plan = std::make_shared<MoERoutedExpertPlacementPlan>();
                config.moe_routed_expert_plan->owner_order =
                    config.routed_expert_owner_order;
            }
            return config.moe_routed_expert_plan;
        }

        RoutedExpertPlacementTopology parseRoutedExpertPlacementTopologyValue(
            const std::string &value,
            bool &enabled)
        {
            const std::string normalized = normalizeToken(value);
            if (normalized == "off" || normalized == "disabled" || normalized == "false")
            {
                enabled = false;
                return RoutedExpertPlacementTopology::TieredOverlay;
            }
            if (normalized == "tiered_overlay")
            {
                enabled = true;
                return RoutedExpertPlacementTopology::TieredOverlay;
            }
            if (normalized == "single_domain")
            {
                enabled = true;
                return RoutedExpertPlacementTopology::SingleDomain;
            }
            throw std::invalid_argument(
                "Invalid routed-expert placement topology: '" + value +
                "' (valid: off, single-domain, tiered-overlay)");
        }

        void applyRoutedExpertPlacementTopology(
            OrchestrationConfig &config,
            const std::string &value)
        {
            bool enabled = false;
            const auto topology = parseRoutedExpertPlacementTopologyValue(value, enabled);
            auto plan = ensureMoERoutedExpertPlacementPlan(config);
            plan->enabled = enabled;
            if (enabled)
            {
                plan->topology = topology;
            }
        }

        RoutedExpertResidencyPolicy parseRoutedExpertResidencyPolicyValue(const std::string &value)
        {
            const std::string normalized = normalizeToken(value);
            if (normalized == "disabled" || normalized == "off" || normalized == "none")
                return RoutedExpertResidencyPolicy::Disabled;
            if (normalized == "static_by_id")
                return RoutedExpertResidencyPolicy::StaticById;
            if (normalized == "histogram" || normalized == "histogram_tiered_cache")
                return RoutedExpertResidencyPolicy::HistogramTieredCache;
            if (normalized == "explicit_masks")
                return RoutedExpertResidencyPolicy::ExplicitMasks;
            if (normalized == "rebalanced" || normalized == "routed_tier_rebalanced" || normalized == "routed_tier_rebalance")
                return RoutedExpertResidencyPolicy::RoutedTierRebalanced;
            throw std::invalid_argument("Invalid routed-expert residency policy: '" + value + "' (valid: static-by-id, histogram, explicit-masks, rebalanced)");
        }

        /** @brief Adapt expanded declarations through the compact typed grammar. */
        RoutedExpertDomain parseMoERoutedExpertDomainSpec(const std::string &spec)
        {
            return ExpertTierDefinition::parseDomain(spec);
        }

        /** @brief Share capacity validation between expanded and compact tiers. */
        RoutedExpertTier parseMoERoutedExpertTierSpec(const std::string &spec)
        {
            return ExpertTierDefinition::parsePlacement(spec);
        }

        /** @brief Append one compact declaration to the existing overlay authority. */
        void appendExpertTier(OrchestrationConfig &config, const std::string &spec)
        {
            auto definition = ExpertTierDefinition::parse(spec);
            auto plan = ensureMoERoutedExpertPlacementPlan(config);
            plan->enabled = true;
            if (plan->continuation_dense_policy_intent != MoEContinuationDensePolicyIntent::Explicit)
                plan->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Automatic;
            if (!definition.tier.isStorageTier())
                plan->domains.push_back(std::move(definition.domain));
            plan->routed_tiers.push_back(std::move(definition.tier));
        }

        std::string formatMoERoutedExpertPlacementValidationErrors(
            const std::vector<std::string> &errors)
        {
            std::ostringstream message;
            message << "Invalid MoE routed-expert placement configuration:";
            for (const auto &error : errors)
            {
                message << "\n - " << error;
            }
            return message.str();
        }

        void parseMoERoutedExpertPlacementYamlBlock(const std::string &yaml, OrchestrationConfig &config)
        {
            std::istringstream stream(yaml);
            std::string line;
            bool in_moe_block = false;
            std::string current_moe_section;

            while (std::getline(stream, line))
            {
                const std::string trimmed = trim(line);
                if (trimmed.empty() || trimmed[0] == '#')
                {
                    continue;
                }

                const size_t indent = leadingWhitespace(line);
                if (indent == 0 && trimmed == "moe_expert_parallel:")
                {
                    throw std::invalid_argument(
                        "Obsolete YAML block 'moe_expert_parallel'; use "
                        "'moe_routed_expert_placement'");
                }
                if (!in_moe_block)
                {
                    if (indent == 0 && trimmed == "moe_routed_expert_placement:")
                    {
                        in_moe_block = true;
                        current_moe_section.clear();
                        ensureMoERoutedExpertPlacementPlan(config);
                    }
                    continue;
                }

                if (indent == 0)
                {
                    in_moe_block = false;
                    current_moe_section.clear();
                    if (trimmed == "moe_routed_expert_placement:")
                    {
                        in_moe_block = true;
                        ensureMoERoutedExpertPlacementPlan(config);
                    }
                    continue;
                }

                auto plan = ensureMoERoutedExpertPlacementPlan(config);

                if (trimmed.rfind("-", 0) == 0)
                {
                    const std::string item = stripOuterQuotes(trim(trimmed.substr(1)));
                    if (current_moe_section == "domains")
                    {
                        plan->domains.push_back(parseMoERoutedExpertDomainSpec(item));
                    }
                    else if (current_moe_section == "routed_tiers")
                    {
                        plan->routed_tiers.push_back(parseMoERoutedExpertTierSpec(item));
                    }
                    continue;
                }

                if (trimmed.back() == ':' && trimmed.find(':') == trimmed.size() - 1)
                {
                    current_moe_section = normalizeToken(trimmed.substr(0, trimmed.size() - 1));
                    continue;
                }

                const size_t colon_pos = trimmed.find(':');
                if (colon_pos == std::string::npos)
                {
                    continue;
                }

                const std::string key = normalizeToken(trimmed.substr(0, colon_pos));
                const std::string value = stripOuterQuotes(trim(trimmed.substr(colon_pos + 1)));

                if (current_moe_section == "residency" && key == "mode")
                {
                    plan->residency_policy = parseRoutedExpertResidencyPolicyValue(value);
                    continue;
                }

                if (key == "enabled")
                {
                    plan->enabled = parseBoolValue(value);
                }
                else if (key == "topology")
                {
                    applyRoutedExpertPlacementTopology(config, value);
                }
                else if (key == "continuation_domain")
                {
                    plan->continuation_domain = value;
                }
                else if (key == "base_model_domain" || key == "base_domain")
                {
                    plan->base_model_domain = value;
                }
                else if (key == "shared_expert_domain" || key == "shared_domain")
                {
                    plan->shared_expert_domain = value;
                }
                else if (key == "dense_policy")
                {
                    plan->continuation_domain_spec.setDensePolicy(parseDenseParallelPolicyValue(value));
                    plan->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
                }
                else if (key == "residency_mode")
                {
                    plan->residency_policy = parseRoutedExpertResidencyPolicyValue(value);
                }
                else if (key == "owner_order")
                {
                    applyRoutedExpertOwnerOrder(config, value);
                }
            }
        }
    } // anonymous namespace

    // =========================================================================
    // Static helpers
    // =========================================================================

    std::vector<GlobalDeviceAddress> OrchestrationConfigParser::parseDeviceList(const std::string &spec)
    {
        std::vector<GlobalDeviceAddress> devices;
        auto parts = split(spec, ',');

        for (const auto &part : parts)
        {
            auto addr = GlobalDeviceAddress::tryParse(part);
            if (!addr)
            {
                throw std::invalid_argument("Invalid device specification: '" + part + "'");
            }
            devices.push_back(*addr);
        }

        return devices;
    }

    std::vector<float> OrchestrationConfigParser::parseWeightList(const std::string &spec)
    {
        std::vector<float> weights;
        auto parts = split(spec, ',');

        for (const auto &part : parts)
        {
            try
            {
                float w = std::stof(part);
                weights.push_back(w);
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument("Invalid weight value: '" + part + "'");
            }
        }

        return weights;
    }

    std::vector<std::pair<int, GlobalDeviceAddress>> OrchestrationConfigParser::parseDeviceMap(
        const std::string &spec)
    {
        std::vector<std::pair<int, GlobalDeviceAddress>> device_map;
        auto parts = split(spec, ',');

        for (const auto &part : parts)
        {
            size_t eq_pos = part.find('=');
            if (eq_pos == std::string::npos)
            {
                throw std::invalid_argument(
                    "Invalid device map entry: '" + part + "'. Expected format: rank=device");
            }

            int rank;
            try
            {
                rank = std::stoi(part.substr(0, eq_pos));
            }
            catch (const std::exception &)
            {
                throw std::invalid_argument("Invalid rank in device map: '" + part.substr(0, eq_pos) + "'");
            }

            std::string device_spec = part.substr(eq_pos + 1);
            std::string lower = toLower(device_spec);

            if (lower == "cpu")
            {
                device_map.emplace_back(rank, GlobalDeviceAddress::cpu(0));
            }
            else if (lower.rfind("cpu:", 0) == 0)
            {
                try
                {
                    int numa = std::stoi(device_spec.substr(4));
                    if (numa < 0)
                    {
                        throw std::invalid_argument("negative NUMA");
                    }
                    device_map.emplace_back(rank, GlobalDeviceAddress::cpu(numa));
                }
                catch (const std::exception &)
                {
                    throw std::invalid_argument("Invalid CPU device in device map: '" + device_spec + "' (expected cpu or cpu:<numa>)");
                }
            }
            else
            {
                auto addr = GlobalDeviceAddress::tryParse(device_spec);
                if (!addr)
                {
                    throw std::invalid_argument("Invalid device in device map: '" + device_spec + "'");
                }

                device_map.emplace_back(rank, *addr);
            }
        }

        return device_map;
    }

    namespace
    {
        /**
         * @brief Preserve parsed locality intent for each explicit rank mapping.
         * @param spec Already validated rank=device declarations.
         * @return Rank-local NUMA intent; bare CPU retains automatic placement.
         */
        std::vector<std::pair<int, bool>> parseDeviceMapNumaExplicit(const std::string &spec)
        {
            std::vector<std::pair<int, bool>> explicitness;
            auto parts = split(spec, ',');

            for (const auto &part : parts)
            {
                size_t eq_pos = part.find('=');
                if (eq_pos == std::string::npos)
                {
                    throw std::invalid_argument(
                        "Invalid device map entry: '" + part + "'. Expected format: rank=device");
                }

                int rank;
                try
                {
                    rank = std::stoi(part.substr(0, eq_pos));
                }
                catch (const std::exception &)
                {
                    throw std::invalid_argument("Invalid rank in device map: '" + part.substr(0, eq_pos) + "'");
                }

                const std::string device_spec = part.substr(eq_pos + 1);
                const std::string lower = toLower(device_spec);

                // Punctuation describes serialization, not resolved locality.
                // In particular localhost:-1:<backend>:0 is still unresolved.
                explicitness.emplace_back(
                    rank, lower != "cpu" &&
                              GlobalDeviceAddress::parse(device_spec).hasValidNuma());
            }

            return explicitness;
        }
    }

    // =========================================================================
    // Structured CLI specification
    // =========================================================================
    //
    // Every flag lives in one place: a `CliSpec<OrchestrationConfig>` built by
    // `buildSpec()` below. The spec drives both `parseArgs()` (generic
    // parse / validation loop) and `getHelpText()` (auto-formatted) so the
    // two can't drift apart.
    //
    // A handful of flags still need custom setters because they either touch
    // multiple fields (`--device`, `--device-map`, `--deterministic`) or push
    // into a vector (`--define-domain`, `--pp-stage`). Those are wrapped in
    // `setters::custom(...)` inline; everything else uses the generic helpers
    // from `CliSpec.h`.

    namespace
    {
        using Opt = CliOption<OrchestrationConfig>;

        // Small helpers to bridge existing enum parsers (which return
        // std::optional) into CliSpec setters.
        template <typename EnumT, typename Parser>
        Opt::Setter enumSetter(EnumT OrchestrationConfig::*member,
                               Parser parser,
                               std::string option_name,
                               std::string valid_list)
        {
            return [member, parser, option_name, valid_list](OrchestrationConfig &c,
                                                             const std::string &v)
            {
                auto parsed = parser(v);
                if (!parsed)
                {
                    throw std::invalid_argument("Invalid value for " + option_name +
                                                ": '" + v + "' (valid: " + valid_list + ")");
                }
                c.*member = *parsed;
            };
        }

        /** Parsers start with this value, which no user can enter, and settle it once the tiers are known. */
        constexpr std::uint32_t kTransferSlotsNotGiven = 0u;

        /**
         * @brief Choose the movement capacity that the user did not give.
         *
         * Runs after parsing, so memory planning and the runtime see one final number.
         */
        void settleMovementCapacity(OrchestrationConfig &config)
        {
            auto &slots = config.moe_rebalance.migration_transfer_slots;
            if (slots != kTransferSlotsNotGiven)
                return;
            bool cpu = false, gpu = false;
            if (const auto &plan = config.moe_routed_expert_plan; plan && plan->enabled)
                for (const auto &domain : plan->domains)
                    for (const auto &participant : domain.participants)
                        (participant.isCPU() ? cpu : gpu) = true;
            slots = cpu && gpu ? moe_rebalance_policy::kDefaultMixedTierMigrationTransferSlots
                               : moe_rebalance_policy::kDefaultMigrationTransferSlots;
        }
    } // namespace

    CliSpec<OrchestrationConfig> OrchestrationConfigParser::buildSpec()
    {
        CliSpec<OrchestrationConfig> spec;

        // Preserve the order in which categories appear in --help.
        spec.addCategory("Model Configuration")
            .addCategory("Inference Configuration")
            .addCategory("Serving Configuration")
            .addCategory("Sampling Configuration")
            .addCategory("Chat Configuration")
            .addCategory("Benchmark Configuration")
            .addCategory("Server Configuration")
            .addCategory("Fused Attention")
            .addCategory("MPI Bootstrap")
            .addCategory("Automatic Planning")
            .addCategory("Device Assignment")
            .addCategory("Tensor Parallelism")
            .addCategory("Pipeline Parallelism")
            .addCategory("Named Domains (advanced)")
            .addCategory("Collective Backend")
            .addCategory("Introspection")
            .addCategory("Config File")
            .addCategory("MoE Configuration")
            .addCategory("Precision")
            .addCategory("Prefix Cache")
            .addCategory("MTP")
            .addCategory("Heterogeneous Mode")
            .addCategory("Verbosity");

        // One option authority for both `plan` and `serve`. Filters replace a
        // previous YAML set rather than unexpectedly widening it by union.
        spec.add({
            .long_name = "--auto",
            .category = "Automatic Planning",
            .description = "Choose an execution plan (default without explicit placement); conflicts with declared topology",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &) {
                c.planning_mode = OrchestrationPlanningMode::Automatic;
            }),
        });
        spec.add({
            .long_name = "--planning-mode",
            .category = "Automatic Planning",
            .value_label = "<auto|apply>",
            .description = "Choose automatically, or apply declared placement without re-optimization",
            .valid_values = {"auto", "apply"},
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.planning_mode = parsePlanningMode(v);
            }),
        });
        spec.add({
            .long_name = "--only-backends",
            .category = "Automatic Planning",
            .value_label = "<cpu,cuda,rocm>",
            .description = "Hard compute-backend restriction for auto; does not exclude host control/storage",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.only_backends = parseOrchestrationBackendList(v);
            }),
        });
        spec.add({
            .long_name = "--only-strategies",
            .category = "Automatic Planning",
            .value_label = "<single,tp,pp,expert-overlay>",
            .description = "Hard execution-strategy restriction for auto (comma-separated)",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.only_strategies = parseOrchestrationStrategyList(v);
            }),
        });
        spec.add({
            .long_name = "--auto-device-counts",
            .category = "Automatic Planning",
            .value_label = "<backend=count,...>",
            .description = "Require exact physical compute-device counts in auto selection (e.g. cuda=2,cpu=2); identities and placement remain automatic",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.device_counts = parseAutomaticDeviceCounts(v);
            }),
        });
        spec.add({
            .long_name = "--auto-pipeline-stage-widths",
            .category = "Automatic Planning",
            .value_label = "<width,...>",
            .description = "Require ordered positive PP stage device counts; identities and layer cuts remain automatic",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.pipeline_stage_widths = parseAutomaticPipelineStageWidths(v);
            }),
        });
        spec.add({
            .long_name = "--prefer-backend",
            .category = "Automatic Planning",
            .value_label = "<cpu|cuda|rocm>",
            .description = "Soft backend preference; cannot override a hard filter or admission",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.prefer_backend = parseOrchestrationComputeBackend(v);
            }),
        });
        spec.add({
            .long_name = "--plan-workload",
            .category = "Automatic Planning",
            .value_label = "<prefill,generation>",
            .description = "Expected token counts for auto ranking; must fit context, does not limit inference",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.workload = parseOrchestrationPlanningWorkload(v);
            }),
        });
        spec.add({
            .long_name = "--auto-hosts",
            .category = "Automatic Planning",
            .value_label = "<best-subset|all>",
            .description = "Choose a host subset (default), or require compute on every discovered physical host",
            .valid_values = {"best-subset", "all"},
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.host_participation = parseAutomaticHostParticipation(v);
            }),
        });
        spec.add({
            .long_name = "--prefer-strategy",
            .category = "Automatic Planning",
            .value_label = "<single|tp|pp|expert-overlay>",
            .description = "Soft strategy preference; never changes an applied plan",
            .setter = setters::custom<OrchestrationConfig>([](OrchestrationConfig &c, const std::string &v) {
                c.automatic_planning.prefer_strategy = parseOrchestrationStrategy(v);
            }),
        });

        // --- Model Configuration ---------------------------------------------
        spec.add({
            .short_name = "-m",
            .long_name = "--model",
            .category = "Model Configuration",
            .value_label = "<path>",
            .description = "Path to GGUF model file (required)",
            .setter = setters::assignString(&OrchestrationConfig::model_path),
        });
        spec.add({
            .long_name = "--mmproj",
            .category = "Model Configuration",
            .value_label = "<path>",
            .description = "Vision projector GGUF (llama.cpp mmproj) enabling image input for a vision checkpoint",
            .setter = setters::assignString(&OrchestrationConfig::mmproj_path),
        });
        spec.add({
            .long_name = "--vision-tower-device",
            .category = "Model Configuration",
            .value_label = "<auto|cpu|gpu>",
            .description = "Device placement for the --mmproj vision tower (default: auto, same device as continuation; cpu saves GPU VRAM)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &config, const std::string &value) {
                    if (value == "auto") config.vision_tower_device = OrchestrationConfig::VisionTowerDevice::Auto;
                    else if (value == "cpu") config.vision_tower_device = OrchestrationConfig::VisionTowerDevice::CPU;
                    else if (value == "gpu") config.vision_tower_device = OrchestrationConfig::VisionTowerDevice::GPU;
                    else throw std::invalid_argument("--vision-tower-device must be one of: auto, cpu, gpu (got '" + value + "')");
                }),
        });
        spec.add({
            .short_name = "-c",
            .long_name = "--context-length",
            .category = "Model Configuration",
            .value_label = "<n>",
            .description = "Maximum context/sequence length (default: 4096)",
            .setter = setters::parseInt(&OrchestrationConfig::max_seq_len, "--context-length"),
        });
        spec.add({
            .long_name = "--prefill-max-bucket-size",
            .category = "Model Configuration",
            .value_label = "<rows>",
            .description = "Maximum rows per captured prefill chunk (default: " +
                std::to_string(kDefaultPrefillGraphMaxBucketSize) +
                "); preserves context length; replaces LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &config, const std::string &value)
                {
                    config.prefill_max_bucket_size =
                        parsePositiveIntValue(value, "--prefill-max-bucket-size");
                }),
        });
        spec.add({
            .long_name = "--mmap",
            .category = "Model Configuration",
            .description = "Use memory-mapped file loading (default)",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::use_mmap),
        });
        spec.add({
            .long_name = "--no-mmap",
            .category = "Model Configuration",
            .description = "Disable memory-mapped file loading",
            .setter = setters::assignBoolFalse(&OrchestrationConfig::use_mmap),
        });

        // --- Inference Configuration -----------------------------------------
        spec.add({
            .short_name = "-p",
            .long_name = "--prompt",
            .category = "Inference Configuration",
            .value_label = "<text>",
            .description = "Input prompt text",
            .setter = [](OrchestrationConfig &config, const std::string &value)
            {
                config.prompt = value;
                config.prompt_was_explicitly_provided = true;
            },
        });
        spec.add({
            .short_name = "-n",
            .long_name = "--n-predict",
            .category = "Inference Configuration",
            .value_label = "<n>",
            .description = "Tokens to generate (-1 = until EOS, default: -1)",
            .setter = setters::parseInt(&OrchestrationConfig::n_predict, "--n-predict"),
        });
        spec.add({
            .long_name = "--parallel",
            .category = "Serving Configuration",
            .value_label = "<n>",
            .description = "Requests that run at the same time (serve, benchmark; default 1). Exact: startup fails if the system cannot provide it. A server lets up to 32 more requests wait in arrival order; beyond that it answers 503.",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &config, const std::string &value)
                {
                    config.parallel = parsePositiveIntValue(value, "--parallel");
                }),
        });

        spec.add({
            .long_name = "--threads",
            .category = "Inference Configuration",
            .value_label = "<n>",
            .description = "Thread count override for OpenMP / BLAS (-1 = auto)",
            .setter = setters::parseInt(&OrchestrationConfig::n_threads, "--threads"),
        });
        spec.add({
            .short_name = "-s",
            .long_name = "--seed",
            .category = "Inference Configuration",
            .value_label = "<n>",
            .description = "Random seed (-1 = random, default: -1)",
            .setter = setters::parseInt(&OrchestrationConfig::seed, "--seed"),
        });

        // --- Sampling Configuration ------------------------------------------
        spec.add({
            .short_name = "-t",
            .long_name = "--temperature",
            .category = "Sampling Configuration",
            .value_label = "<f>",
            .description = "Sampling temperature (default: 0.8; 0 = greedy)",
            .setter = setters::parseFloat(&OrchestrationConfig::temperature, "--temperature"),
        });
        spec.add({
            .long_name = "--top-k",
            .category = "Sampling Configuration",
            .value_label = "<n>",
            .description = "Top-K sampling (default: 40)",
            .setter = setters::parseInt(&OrchestrationConfig::top_k, "--top-k"),
        });
        spec.add({
            .long_name = "--top-p",
            .category = "Sampling Configuration",
            .value_label = "<f>",
            .description = "Top-P (nucleus) sampling (default: 0.9)",
            .setter = setters::parseFloat(&OrchestrationConfig::top_p, "--top-p"),
        });
        spec.add({
            .long_name = "--deterministic",
            .category = "Sampling Configuration",
            .description = "Force greedy sampling (temperature=0) and export "
                           "LLAMINAR_DETERMINISTIC=1 for kernel-level determinism",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.deterministic = true;
                    c.temperature = 0.0f;
                }),
        });

        // --- Chat Configuration ----------------------------------------------
        spec.add({
            .long_name = "--chat",
            .category = "Chat Configuration",
            .description = "Interactive chat mode",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::chat_mode),
        });
        spec.add({
            .long_name = "--chat-single",
            .category = "Chat Configuration",
            .description = "Single prompt with chat template applied",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::single_shot_chat),
        });
        spec.add({
            .long_name = "--system",
            .category = "Chat Configuration",
            .value_label = "<text>",
            .description = "System prompt for chat",
            .setter = setters::assignString(&OrchestrationConfig::system_prompt),
        });
        spec.add({
            .long_name = "--chat-template",
            .category = "Chat Configuration",
            .value_label = "<name>",
            .description = "Override chat template (chatml, llama3, etc.)",
            .setter = setters::assignString(&OrchestrationConfig::chat_template_override),
        });
        spec.add({
            .long_name = "--image",
            .category = "Chat Configuration",
            .value_label = "<path>",
            .description = "Single-shot chat: attach an image file before the prompt (repeatable; requires --mmproj)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &config, const std::string &value) { config.image_paths.push_back(value); }),
        });

        // --- Benchmark Configuration -----------------------------------------
        // NOTE: --benchmark is accepted for backward compatibility but is
        // deprecated.  Use 'llaminar2 benchmark' subcommand instead.
        spec.add({
            .long_name = "--benchmark",
            .category = "Benchmark Configuration",
            .description = "(deprecated) Use 'llaminar2 benchmark' subcommand instead",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::benchmark_mode),
        });
        spec.add({
            .long_name = "--benchmark-campaign",
            .category = "Benchmark Configuration",
            .value_label = "<json-path>",
            .description = "Run validated off/fixed/observe/dynamic MTP cells under one admitted runtime and immutable sampling cohort",
            .setter = [](OrchestrationConfig &config, const std::string &value)
            {
                config.benchmark_campaign_path = value;
                config.benchmark_campaign_was_provided = true;
            },
        });
        spec.add({
            .long_name = "--benchmark-json-output",
            .category = "Benchmark Configuration",
            .value_label = "<path>",
            .description = "Write machine-readable benchmark JSON to a file",
            .setter = setters::assignString(&OrchestrationConfig::benchmark_json_output_path),
        });
        spec.add({
            .long_name = "--prompt-file",
            .category = "Benchmark Configuration",
            .value_label = "<path>",
            .description = "Read the exact benchmark prompt bytes from a text file",
            .setter = [](OrchestrationConfig &config, const std::string &value)
            {
                config.benchmark_prompt_file_path = value;
                config.benchmark_prompt_file_was_provided = true;
            },
        });

        // --- Server Configuration --------------------------------------------
        spec.add({
            .long_name = "--serve",
            .category = "Server Configuration",
            .description = "Start HTTP server (OpenAI-compatible REST API)",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::serve_mode),
        });
        spec.add({
            .long_name = "--port",
            .category = "Server Configuration",
            .value_label = "<n>",
            .description = "Server port (default: 8080)",
            .setter = setters::parseInt(&OrchestrationConfig::serve_port, "--port"),
        });
        spec.add({
            .long_name = "--host",
            .category = "Server Configuration",
            .value_label = "<addr>",
            .description = "Server bind address (default: 127.0.0.1)",
            .setter = setters::assignString(&OrchestrationConfig::serve_host),
        });
        spec.add({
            .long_name = "--served-model-name",
            .category = "Server Configuration",
            .value_label = "<name>",
            .description = "Model id alias returned by GET /v1/models (repeatable)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v.empty())
                        throw std::invalid_argument("--served-model-name requires a non-empty value");
                    c.served_model_names.push_back(v);
                }),
        });
        spec.add({
            .long_name = "--api-key",
            .category = "Server Configuration",
            .value_label = "<key>",
            .description = "Require Authorization: Bearer <key> on /v1/* endpoints",
            .setter = setters::assignString(&OrchestrationConfig::api_key),
        });

        // --- Fused Attention -------------------------------------------------
        spec.add({
            .long_name = "--fused-attention-backend",
            .category = "Fused Attention",
            .value_label = "<type>",
            .description = "Backend: jit (default), reference, tiled, q16",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.fused_attention_backend = parseFusedAttentionBackend(v);
                }),
        });

        // --- MPI Bootstrap ---------------------------------------------------
        spec.add({
            .long_name = "--mpi-procs",
            .category = "MPI Bootstrap",
            .value_label = "<n>",
            .description = "Number of MPI processes (0 = auto)",
            .setter = setters::parseInt(&OrchestrationConfig::mpi_procs, "--mpi-procs"),
        });
        spec.add({
            .long_name = "--mpi-hostfile",
            .aliases = {"--hostfile"},
            .category = "MPI Bootstrap",
            .value_label = "<path>",
            .description = "Cluster hostfile for MPI launch and inventory (alias: --hostfile)",
            .setter = setters::assignString(&OrchestrationConfig::hostfile),
        });
        spec.add({
            .long_name = "--mpi-dry-run",
            .category = "MPI Bootstrap",
            .description = "Print MPI launch command and exit",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::mpi_dry_run),
        });
        spec.add({
            .long_name = "--mpi-verbose",
            .category = "MPI Bootstrap",
            .description = "Verbose MPI output",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::mpi_verbose),
        });
        spec.add({
            .long_name = "--no-mpi-bootstrap",
            .category = "MPI Bootstrap",
            .description = "Disable auto MPI bootstrap (DEBUG ONLY; use for ncu/nsys/perf only)",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::mpi_no_bootstrap),
        });
        spec.add({
            .long_name = "--mpi-oversubscribe",
            .category = "MPI Bootstrap",
            .description = "Allow MPI oversubscription",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::mpi_oversubscribe),
        });
        spec.add({
            .long_name = "--mpi-profile",
            .category = "MPI Bootstrap",
            .value_label = "<mode>",
            .description = "MPI bootstrap profile: auto (default), tuned",
            .valid_values = {"auto", "tuned"},
            .setter = enumSetter(&OrchestrationConfig::mpi_profile,
                                 parseMPIProfile, "--mpi-profile", "auto, tuned"),
        });
        spec.add({
            .long_name = "--scatter-weights",
            .category = "MPI Bootstrap",
            .value_label = "<auto|off>",
            .description = "Automatically scatter missing model/PLE GGUF files from rank 0 to peer hosts over MPI (default: auto)",
            .valid_values = {"auto", "off"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value) {
                    const std::string lower = toLower(value);
                    if (lower == "auto") c.scatter_weights = ModelWeightScatterMode::Auto;
                    else if (lower == "off") c.scatter_weights = ModelWeightScatterMode::Off;
                    else throw std::invalid_argument("--scatter-weights requires 'auto' or 'off', got: " + value);
                }),
        });
        spec.add({
            .long_name = "--scatter-cache-dir",
            .category = "MPI Bootstrap",
            .value_label = "<dir>",
            .description = "Local SSD directory on peer hosts for scattered model/PLE files (default: $HOME/.llaminar/cache/scattered)",
            .setter = setters::assignString(&OrchestrationConfig::scatter_cache_dir),
        });

        // --- Device Assignment -----------------------------------------------
        spec.add({
            .short_name = "-d",
            .long_name = "--device",
            .category = "Device Assignment",
            .value_label = "<spec>",
            .description = "Device for this rank. cuda:N / rocm:N for GPUs; "
                           "cpu selects all local NUMA nodes; cpu:N selects one",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                {
                    std::string lower = toLower(value);
                    if (lower == "cpu")
                    {
                        c.device_for_this_rank = GlobalDeviceAddress::cpu(0);
                        c.device_for_this_rank_numa_explicit = false;
                        c.cpu_global_tp_all_local = true;
                        return;
                    }
                    if (lower.rfind("cpu:", 0) == 0)
                    {
                        try
                        {
                            int numa = std::stoi(value.substr(4));
                            if (numa < 0)
                                throw std::invalid_argument("negative NUMA");
                            c.device_for_this_rank = GlobalDeviceAddress::cpu(numa);
                            c.device_for_this_rank_numa_explicit = true;
                            c.cpu_global_tp_all_local = false;
                        }
                        catch (const std::exception &)
                        {
                            throw std::invalid_argument(
                                "Invalid CPU device specification: '" + value +
                                "' (expected cpu or cpu:<numa>)");
                        }
                        return;
                    }
                    auto addr = GlobalDeviceAddress::tryParse(value);
                    if (!addr)
                        throw std::invalid_argument(
                            "Invalid device specification: '" + value + "'");
                    c.device_for_this_rank = *addr;
                    c.device_for_this_rank_numa_explicit = addr->hasValidNuma();
                    c.cpu_global_tp_all_local = false;
                }),
        });
        spec.add({
            .long_name = "--device-mode",
            .category = "Device Assignment",
            .value_label = "<mode>",
            .description = "Assignment mode: auto, local_gpu, round_robin, explicit "
                           "(dashes also accepted: local-gpu, round-robin)",
            .setter = enumSetter(&OrchestrationConfig::device_mode,
                                 parseDeviceAssignmentMode, "--device-mode",
                                 "auto, local_gpu, round_robin, explicit"),
        });
        spec.add({
            .long_name = "--device-map",
            .category = "Device Assignment",
            .value_label = "<map>",
            .description = "Explicit rank->device mapping, e.g. \"0=cuda:0,1=cuda:1\"",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.device_map = parseDeviceMap(v);
                    c.device_map_numa_explicit = parseDeviceMapNumaExplicit(v);
                    c.device_mode = DeviceAssignmentMode::EXPLICIT;
                }),
        });

        // --- Tensor Parallelism ----------------------------------------------
        spec.add({
            .short_name = "-tp",
            .long_name = "--tensor-parallelism-degree",
            .category = "Tensor Parallelism",
            .value_label = "<n>",
            .description = "TP parallelism degree",
            .setter = setters::parseInt(&OrchestrationConfig::tp_degree,
                                        "--tensor-parallelism-degree"),
        });
        spec.add({
            .long_name = "--tp-scope",
            .category = "Tensor Parallelism",
            .value_label = "<scope>",
            .description = "Scope: auto, rank_local, node_local, global, hybrid",
            .setter = enumSetter(&OrchestrationConfig::tp_scope,
                                 parseTpScope, "--tp-scope",
                                 "auto, rank_local, node_local, global, hybrid"),
        });
        spec.add({
            .long_name = "--tp-devices",
            .category = "Tensor Parallelism",
            .value_label = "<list>",
            .description = "Device list, e.g. \"cuda:0,cuda:1\"",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.tp_devices = parseDeviceList(v);
                }),
        });
        spec.add({
            .long_name = "--tp-weights",
            .category = "Tensor Parallelism",
            .value_label = "<list>",
            .description = "Weight distribution (requires --tp-devices), e.g. \"0.73,0.27\"",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.tp_weights = parseWeightList(v);
                }),
        });

        // --- Pipeline Parallelism --------------------------------------------
        spec.add({
            .short_name = "-pp",
            .long_name = "--pipeline-parallelism-degree",
            .category = "Pipeline Parallelism",
            .value_label = "<n>",
            .description = "PP parallelism degree",
            .setter = setters::parseInt(&OrchestrationConfig::pp_degree,
                                        "--pipeline-parallelism-degree"),
        });
        spec.add({
            .long_name = "--pp-split",
            .category = "Pipeline Parallelism",
            .value_label = "<mode>",
            .description = "Layer split: equal, weighted, manual",
            .setter = enumSetter(&OrchestrationConfig::pp_split,
                                 parsePpSplitMode, "--pp-split",
                                 "equal, weighted, manual"),
        });

        // --- Named Domains (advanced) ----------------------------------------
        spec.add({
            .long_name = "--define-domain",
            .category = "Named Domains (advanced)",
            .value_label = "<spec>",
            .description = "Define domain: \"name=dev1,dev2[;weights=w1,w2][;backend=type][;scope=rank_local|node_local|global][;owner=N][;ranks=0,1,...]\"",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.domain_definitions.push_back(DomainDefinition::parse(v));
                }),
        });
        spec.add({
            .long_name = "--pp-stage",
            .category = "Named Domains (advanced)",
            .value_label = "<spec>",
            .description = "Define PP stage: \"stage_id=domain:first_layer-last_layer\"",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.pp_stage_definitions.push_back(PPStageDefinition::parse(v));
                }),
        });

        // --- Collective Backend ----------------------------------------------
        spec.add({
            .short_name = "-b",
            .long_name = "--backend",
            .category = "Collective Backend",
            .value_label = "<type>",
            .description = "Default collective: auto, nccl, rccl, upi, mpi, host, heterogeneous",
            .setter = enumSetter(&OrchestrationConfig::default_backend,
                                 parseCollectiveBackendType, "--backend",
                                 "auto, nccl, rccl, upi, mpi, host, heterogeneous"),
        });

        // --- Introspection ---------------------------------------------------
        spec.add({
            .long_name = "--dry-run",
            .category = "Introspection",
            .description = "Validate configuration and cluster inventory, then exit",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::dry_run),
        });
        spec.add({
            .long_name = "--explain-placement",
            .category = "Introspection",
            .description = "Dump resolved orchestration plan on rank 0",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::explain_placement),
        });
        spec.add({
            .long_name = "--show-topology",
            .category = "Introspection",
            .description = "Show detected CPU topology and exit",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::show_topology),
        });
        spec.add({
            .long_name = "--show-numa",
            .category = "Introspection",
            .description = "Show NUMA configuration and exit",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::show_numa),
        });
        spec.add({
            .long_name = "--validate-only",
            .category = "Introspection",
            .description = "Validate configuration and exit",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::validate_only),
        });
        spec.add({
            .long_name = "--list-devices",
            .category = "Introspection",
            .description = "List available devices and exit",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::list_devices),
        });

        // --- Config File -----------------------------------------------------
        // Loaded as the base config in the first pass of parseArgs; on the
        // second pass we just record the path so downstream code sees it.
        spec.add({
            .long_name = "--config",
            .category = "Config File",
            .value_label = "<path>",
            .description = "Load authored YAML or a versioned JSON configuration; CLI flags override it",
            .setter = setters::assignString(&OrchestrationConfig::config_file_path),
        });

        // --- MoE Configuration -----------------------------------------------
        spec.add({
            .long_name = "--moe-shared-gpu",
            .category = "MoE Configuration",
            .description = "Place shared experts on GPU (default)",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::moe_shared_experts_gpu),
        });
        spec.add({
            .long_name = "--moe-shared-cpu",
            .category = "MoE Configuration",
            .description = "Place shared experts on CPU",
            .setter = setters::assignBoolFalse(&OrchestrationConfig::moe_shared_experts_gpu),
        });
        spec.add({
            .long_name = "--moe-sparse-gpu",
            .category = "MoE Configuration",
            .description = "Place sparse experts on GPU",
            .setter = setters::assignBoolFalse(&OrchestrationConfig::moe_sparse_experts_cpu),
        });
        spec.add({
            .long_name = "--moe-sparse-cpu",
            .category = "MoE Configuration",
            .description = "Place sparse experts on CPU (default)",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::moe_sparse_experts_cpu),
        });
        spec.add({
            .long_name = "--moe-routed-expert-compute",
            .category = "MoE Configuration",
            .value_label = "<policy>",
            .description = "Routed-expert compute distribution: auto, apportioned, replicated, tensor-sharded, or gate-up-owned-down-columns. "
                           "With --auto, MoE planning defaults to tensor-sharded on supported homogeneous GPU TP and same-node GPU TP plus CPU TP layouts, subject to original source geometry. "
                           "Manually declared placement follows its domain policies and topology defaults. Explicit compute modes take precedence.",
            .valid_values = {"auto", "apportioned", "replicated", "tensor-sharded", "gate-up-owned-down-columns"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.routed_expert_compute_policy = parseRoutedExpertComputePolicyValue(v);
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-owner-order",
            .category = "MoE Configuration",
            .value_label = "<order>",
            .description = "Static whole-expert ownership order: ordinal (default), random",
            .valid_values = {"ordinal", "random"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    applyRoutedExpertOwnerOrder(c, v);
                }),
        });
        spec.add({
            .long_name = "--moe-hot-expert-cache",
            .category = "MoE Configuration",
            .value_label = "<count|percent|off>",
            .description = "Remote hot expert replica upper bound per layer/device (default: off); explicit positive values use native GPU admission after complete model coverage",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_hot_expert_cache = parseMoEHotExpertCacheValue(v);
                }),
        });
        spec.add({
            .long_name = "--moe-residency-maintenance",
            .category = "MoE Configuration",
            .value_label = "<mode>",
            .description = "Durable routed-expert residency maintenance: off, observe, dynamic (default); independent of current-batch LLEP",
            .valid_values = {"off", "observe", "dynamic"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.mode = parseMoERebalanceModeValue(v);
                }),
        });
        spec.add({
            .long_name = "--moe-residency-maintenance-window",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description =
                std::string(
                    "Decode histogram window size for durable expert residency maintenance (default: ") +
                std::to_string(
                    moe_rebalance_policy::kDefaultMaintenanceWindowTokens) +
                ")",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.window_size = std::stoi(v);
                }),
        });
        spec.add({
            .long_name = "--moe-residency-maintenance-max-window",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description =
                std::string(
                    "Maximum adaptive expert residency maintenance window (default: ") +
                std::to_string(
                    moe_rebalance_policy::kDefaultMaintenanceMaxWindowTokens) +
                "; 0 disables growth)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.max_window_size = std::stoi(v);
                }),
        });
        spec.add({
            .long_name = "--moe-residency-maintenance-window-growth",
            .category = "MoE Configuration",
            .value_label = "<factor>",
            .description = "Adaptive expert residency maintenance window growth factor (default: 1.5)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.window_growth_factor = std::stof(v);
                }),
        });
        spec.add({
            .long_name = "--moe-migration-payoff-horizon-tokens",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description =
                "Tokens over which an expert move must pay off. 0 derives this, the gain and the cost of moving from "
                "completed inference steps (default: 0). Placements without CPU experts use " +
                std::to_string(
                    moe_rebalance_policy::kDefaultMigrationPayoffHorizonTokens) +
                " instead of 0",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.migration_payoff_horizon_tokens =
                        parseNonNegativeUint64Value(
                            v,
                            "--moe-migration-payoff-horizon-tokens");
                }),
        });
        spec.add({
            .long_name = "--moe-migration-transfer-slots",
            .category = "MoE Configuration",
            .value_label = "<slots>",
            .description =
                std::string(
                    "Preallocated expert-migration staging/event/command slots (default: ") +
                std::to_string(
                    moe_rebalance_policy::kDefaultMigrationTransferSlots) +
                ", or " +
                std::to_string(
                    moe_rebalance_policy::kDefaultMixedTierMigrationTransferSlots) +
                " when expert tiers are declared on GPUs and CPUs)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.migration_transfer_slots =
                        parsePositiveUint32Value(
                            v,
                            "--moe-migration-transfer-slots");
                }),
        });
        spec.add({
            .long_name = "--moe-migration-execution-streams",
            .category = "MoE Configuration",
            .value_label = "<streams>",
            .description =
                std::string(
                    "Physical background GPU streams shared by migration slots; defaults to min(slot count, ") +
                std::to_string(
                    moe_rebalance_policy::kDefaultMigrationExecutionStreams) +
                ")",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.migration_execution_streams =
                        parsePositiveUint32Value(
                            v,
                            "--moe-migration-execution-streams");
                }),
        });
        spec.add({
            .long_name = "--moe-migration-cycles-per-wave",
            .category = "MoE Configuration",
            .value_label = "<cycles>",
            .description = "Active economical migration cycles admitted per wave; defaults to the physical transfer-slot count",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.migration_cycles_per_wave =
                        parsePositiveUint32Value(
                            v,
                            "--moe-migration-cycles-per-wave");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-assignment-window",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description = "Fixed request-local current-batch routed-prefill assignment window; 0 keeps one ordinary prefill transaction unless prefix cache supplies a block boundary",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.assignment_window_tokens =
                        parseNonNegativeIntValue(
                            v,
                            "--moe-routed-prefill-assignment-window");
                }),
        });
        spec.add({
            .long_name = "--moe-overlay-prefill-segment-rows",
            .category = "MoE Configuration",
            .value_label = "<rows>",
            .description =
                "Maximum live token rows in one captured ExpertOverlay prefill "
                "segment (default: " +
                std::to_string(kDefaultExpertOverlayPrefillSegmentRows) +
                "; derived from the serving bucket cap and retained graph-cache budget)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.overlay_segment_rows =
                        parsePositiveIntValue(
                            v,
                            "--moe-overlay-prefill-segment-rows");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-least-loaded-min-routed-rows",
            .category = "MoE Configuration",
            .value_label = "<rows>",
            .description = "Minimum M*top-k routed rows for transfer-backed least-loaded ordinary prefill (default: 8192; 0 forces every ordinary prefill)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.least_loaded_min_routed_rows =
                        parseNonNegativeUint64Value(
                            v,
                            "--moe-routed-prefill-least-loaded-min-routed-rows");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-llep-alpha-numerator",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Current-batch LLEP capacity alpha numerator (default: 1)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.llep_alpha_numerator =
                        parsePositiveUint32Value(
                            v,
                            "--moe-routed-prefill-llep-alpha-numerator");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-llep-alpha-denominator",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Current-batch LLEP capacity alpha denominator (default: 1)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.llep_alpha_denominator =
                        parsePositiveUint32Value(
                            v,
                            "--moe-routed-prefill-llep-alpha-denominator");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-llep-lambda-numerator",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Current-batch LLEP balanced-skip lambda numerator (default: 13)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.llep_lambda_numerator =
                        parsePositiveUint32Value(
                            v,
                            "--moe-routed-prefill-llep-lambda-numerator");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-llep-lambda-denominator",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Current-batch LLEP balanced-skip lambda denominator (default: 10)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_routed_prefill.llep_lambda_denominator =
                        parsePositiveUint32Value(
                            v,
                            "--moe-routed-prefill-llep-lambda-denominator");
                }),
        });
        spec.add({
            .long_name = "--moe-routed-prefill-llep-disable-balanced-skip",
            .category = "MoE Configuration",
            .description = "Require current-batch LLEP planning even when static-owner EP is balanced",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.moe_routed_prefill.llep_enable_balanced_skip = false;
                }),
        });
        spec.add({
            .long_name = "--moe-dynamic-imbalance-threshold-permille",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Shared Dynamic rebalance imbalance trigger in permille max/min load (default: 1300 = 1.3x)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.dynamic_imbalance_threshold_per_mille =
                        parseNonNegativeUint32Value(v, "--moe-dynamic-imbalance-threshold-permille");
                }),
        });
        spec.add({
            .long_name = "--moe-dynamic-min-improvement-permille",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Shared Dynamic rebalance minimum ratio improvement in permille (default: 50 = 5%)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.dynamic_min_improvement_per_mille =
                        parseNonNegativeUint32Value(v, "--moe-dynamic-min-improvement-permille");
                }),
        });
        spec.add({
            .long_name = "--moe-dynamic-max-swaps-per-layer",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description =
                std::string(
                    "Shared Dynamic paired ownership swaps per layer (default: ") +
                std::to_string(
                    moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer) +
                "; one accepted swap moves two experts)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.dynamic_max_swaps_per_layer =
                        parseNonNegativeUint32Value(v, "--moe-dynamic-max-swaps-per-layer");
                }),
        });
        spec.add({
            .long_name = "--moe-dynamic-max-plan-entries-per-wave",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description =
                std::string(
                    "Shared Dynamic expert movement command entries per rebalance wave/cycle (default: ") +
                std::to_string(
                    moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave) +
                ")",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.dynamic_max_plan_entries_per_wave =
                        parseNonNegativeUint32Value(v, "--moe-dynamic-max-plan-entries-per-wave");
                }),
        });
        spec.add({
            .long_name = "--moe-dynamic-min-window-activations",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Shared Dynamic minimum routed activations in a window before considering movement (default: 64)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.dynamic_min_window_activations =
                        parseNonNegativeUint64Value(v, "--moe-dynamic-min-window-activations");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-maintenance-slack-tokens",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description = "Tokens beyond a full routing window before device-owned maintenance is due",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_maintenance_slack_tokens =
                        parseNonNegativeIntValue(
                            v,
                            "--moe-device-rebalance-maintenance-slack-tokens");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-min-maintenance-period-tokens",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description = "Recurring device-owned maintenance cadence floor; 0 uses window plus slack",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_min_maintenance_period_tokens =
                        parseNonNegativeIntValue(
                            v,
                            "--moe-device-rebalance-min-maintenance-period-tokens");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-initial-maintenance-period-tokens",
            .category = "MoE Configuration",
            .value_label = "<tokens>",
            .description = "First device-owned maintenance cadence; 0 uses the recurring period",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_initial_maintenance_period_tokens =
                        parseNonNegativeIntValue(
                            v,
                            "--moe-device-rebalance-initial-maintenance-period-tokens");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-min-load-spread-improvement",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Device-side rebalance absolute load-spread improvement floor before moving experts (default: 0)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_min_load_spread_improvement =
                        parseNonNegativeUint32Value(v, "--moe-device-rebalance-min-load-spread-improvement");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-min-load-spread-improvement-divisor",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Device-side rebalance relative floor: required improvement >= total routed load / n; 0 disables (default: 15)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_min_load_spread_improvement_divisor =
                        parseNonNegativeUint32Value(
                            v,
                            "--moe-device-rebalance-min-load-spread-improvement-divisor");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-min-wave-spread-improvement-per-payload-slot",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Device-side transfer wave value floor per requested payload slot (default: 256)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_min_wave_spread_improvement_per_payload_slot =
                        parseNonNegativeUint32Value(
                            v,
                            "--moe-device-rebalance-min-wave-spread-improvement-per-payload-slot");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-min-foreign-rows-per-critical-path-payload-slot",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Least-loaded device rebalance useful-work floor in foreign routed rows per serialized critical-path payload slot; 0 disables (default: 0)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance
                        .device_min_foreign_rows_per_critical_path_payload_slot =
                        parseNonNegativeUint32Value(
                            v,
                            "--moe-device-rebalance-min-foreign-rows-per-critical-path-payload-slot");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-min-router-spread-improvement-per-payload-slot",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Device-side transfer wave realized-router-benefit floor per requested payload slot (default: 128)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_min_router_spread_improvement_per_payload_slot =
                        parseNonNegativeUint32Value(
                            v,
                            "--moe-device-rebalance-min-router-spread-improvement-per-payload-slot");
                }),
        });
        spec.add({
            .long_name = "--moe-device-rebalance-max-post-wave-load-spread-permille",
            .category = "MoE Configuration",
            .value_label = "<n>",
            .description = "Device-side transfer wave post-apply max/min load-spread ceiling in permille; 0 disables (default: 100)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_rebalance.device_max_post_wave_load_spread_per_mille =
                        parseNonNegativeUint32Value(
                            v,
                            "--moe-device-rebalance-max-post-wave-load-spread-permille");
                }),
        });
        spec.add({
            .long_name = "--moe-release-raw-expert-weights",
            .category = "MoE Configuration",
            .description = "Release raw routed expert tensors after prepared weights are resident",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.moe_rebalance.release_raw_expert_weights = true;
                }),
        });
        spec.add({
            .long_name = "--moe-startup-seeding",
            .category = "MoE Configuration",
            .value_label = "<policy>",
            .description = "Multi-domain epoch-one startup seeding policy: balanced-domain-union (minimax 1/D floor, default when a routing prior exists), pooled-weighted-mixture, off",
            .valid_values = {"balanced-domain-union", "pooled-weighted-mixture", "off"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    const auto parsed = parseMoERoutedExpertStartupSeedingMode(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid --moe-startup-seeding value '" + v +
                            "' (valid: balanced-domain-union, pooled-weighted-mixture, off)");
                    }
                    if (!c.moe_startup_seeding)
                        c.moe_startup_seeding.emplace();
                    c.moe_startup_seeding->mode = *parsed;
                }),
        });
        spec.add({
            .long_name = "--moe-routing-prior",
            .category = "MoE Configuration",
            .value_label = "<file>",
            .description = "Path to a validated multi-domain MoE routing prior JSON (llaminar.moe-routing-prior v1) for Track 72B epoch-one tier_0 seeding",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v.empty())
                        throw std::invalid_argument("--moe-routing-prior requires a non-empty file path");
                    if (!c.moe_startup_seeding)
                        c.moe_startup_seeding.emplace();
                    c.moe_startup_seeding->prior_path = v;
                }),
        });
        spec.add({
            .long_name = "--moe-routing-prior-export",
            .category = "MoE Configuration",
            .value_label = "<file>",
            .description = "Export observed host-owned per-layer routing counts at shutdown into a multi-domain routing prior JSON (requires --moe-residency-maintenance observe|dynamic and --moe-routing-prior-domain)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v.empty())
                        throw std::invalid_argument("--moe-routing-prior-export requires a non-empty file path");
                    if (!c.moe_startup_seeding)
                        c.moe_startup_seeding.emplace();
                    c.moe_startup_seeding->export_prior_path = v;
                }),
        });
        spec.add({
            .long_name = "--moe-routing-prior-domain",
            .category = "MoE Configuration",
            .value_label = "<name>",
            .description = "Domain label recorded when exporting observed routing counts with --moe-routing-prior-export",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v.empty())
                        throw std::invalid_argument("--moe-routing-prior-domain requires a non-empty domain name");
                    if (!c.moe_startup_seeding)
                        c.moe_startup_seeding.emplace();
                    c.moe_startup_seeding->export_domain_name = v;
                }),
        });
        spec.add({
            .long_name = "--moe-routing-prior-domain-weight",
            .category = "MoE Configuration",
            .value_label = "<weight>",
            .description = "Positive finite domain mixture weight recorded with --moe-routing-prior-export (default: 1.0)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    double parsed_weight = 0.0;
                    try
                    {
                        size_t pos = 0;
                        parsed_weight = std::stod(v, &pos);
                        if (pos != v.size())
                            throw std::invalid_argument("trailing characters");
                    }
                    catch (const std::exception &)
                    {
                        throw std::invalid_argument(
                            "Invalid --moe-routing-prior-domain-weight value '" + v +
                            "' (expected positive finite number)");
                    }
                    if (!std::isfinite(parsed_weight) || parsed_weight <= 0.0)
                    {
                        throw std::invalid_argument(
                            "--moe-routing-prior-domain-weight must be positive and finite");
                    }
                    if (!c.moe_startup_seeding)
                        c.moe_startup_seeding.emplace();
                    c.moe_startup_seeding->export_domain_weight = parsed_weight;
                }),
        });
        spec.add({
            .long_name = "--moe-routing-prior-export-interval-seconds",
            .category = "MoE Configuration",
            .value_label = "<seconds>",
            .description = "Periodic idle-between-requests routing prior export interval in seconds (default: 0, shutdown only; requires --moe-routing-prior-export)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    double parsed_interval = 0.0;
                    try
                    {
                        size_t pos = 0;
                        parsed_interval = std::stod(v, &pos);
                        if (pos != v.size())
                            throw std::invalid_argument("trailing characters");
                    }
                    catch (const std::exception &)
                    {
                        throw std::invalid_argument(
                            "Invalid --moe-routing-prior-export-interval-seconds value '" + v +
                            "' (expected non-negative finite number)");
                    }
                    if (!std::isfinite(parsed_interval) || parsed_interval < 0.0)
                    {
                        throw std::invalid_argument(
                            "--moe-routing-prior-export-interval-seconds must be finite and non-negative");
                    }
                    if (!c.moe_startup_seeding)
                        c.moe_startup_seeding.emplace();
                    c.moe_startup_seeding->export_interval_seconds = parsed_interval;
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-placement",
            .category = "MoE Configuration",
            .value_label = "<topology>",
            .description = "Same-layer routed-expert placement topology: off, single-domain, tiered-overlay",
            .valid_values = {"off", "single-domain", "tiered-overlay"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    applyRoutedExpertPlacementTopology(c, v);
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-continuation-domain",
            .category = "MoE Configuration",
            .value_label = "<domain>",
            .description = "Continuation domain that receives the final routed-expert reduction",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    ensureMoERoutedExpertPlacementPlan(c)->continuation_domain = v;
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-base-model-domain",
            .category = "MoE Configuration",
            .value_label = "<domain>",
            .description = "Dense/non-expert base-model domain (defaults to the continuation domain)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    ensureMoERoutedExpertPlacementPlan(c)->base_model_domain = v;
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-shared-domain",
            .category = "MoE Configuration",
            .value_label = "<domain>",
            .description = "Domain where shared experts execute",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    ensureMoERoutedExpertPlacementPlan(c)->shared_expert_domain = v;
                }),
        });
        spec.add({
            .long_name = "--moe-continuation-dense-tp",
            .category = "MoE Configuration",
            .value_label = "<bool>",
            .description = "Enable dense/non-expert tensor parallelism inside the continuation domain",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto plan = ensureMoERoutedExpertPlacementPlan(c);
                    plan->continuation_domain_spec.dense_tp_enabled = parseBoolValue(v);
                    plan->continuation_domain_spec.refreshDensePolicyFromFlags();
                    plan->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
                }),
        });
        spec.add({
            .long_name = "--moe-continuation-dense-decode-replicated",
            .category = "MoE Configuration",
            .value_label = "<bool>",
            .description = "Use replicated full dense weights for decode while retaining dense TP for prefill",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto plan = ensureMoERoutedExpertPlacementPlan(c);
                    plan->continuation_domain_spec.dense_decode_replicated = parseBoolValue(v);
                    plan->continuation_domain_spec.refreshDensePolicyFromFlags();
                    plan->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
                }),
        });
        spec.add({
            .long_name = "--moe-continuation-dense-policy",
            .category = "MoE Configuration",
            .value_label = "<policy>",
            .description = "Dense/shared continuation policy: replicated, tensor-parallel, tensor-parallel-decode-mirrored-embedding, prefill-tensor-parallel-decode-replicated",
            .valid_values = {
                "replicated",
                "tensor-parallel",
                "tensor-parallel-decode-mirrored-embedding",
                "prefill-tensor-parallel-decode-replicated"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto plan = ensureMoERoutedExpertPlacementPlan(c);
                    plan->continuation_domain_spec.setDensePolicy(parseDenseParallelPolicyValue(v));
                    plan->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-residency",
            .category = "MoE Configuration",
            .value_label = "<policy>",
            .description = "Routed-expert residency policy: static-by-id, histogram, explicit-masks, rebalanced (default: rebalanced; static-by-id when residency maintenance is off)",
            .valid_values = {"static-by-id", "histogram", "explicit-masks", "rebalanced"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    ensureMoERoutedExpertPlacementPlan(c)->residency_policy = parseRoutedExpertResidencyPolicyValue(v);
                }),
        });
        spec.add({
            .long_name = "--expert-tier",
            .category = "MoE Configuration",
            .value_label = "<declaration>",
            .description = "Expert tier: name=devices;priority=N[;memory-mb=N|auto][;expert_compute=policy]. Enables overlay; smallest priority is the default continuation. Scope, ranks, collective and capacity resolve automatically. expert_compute=apportioned distributes whole experts; tensor-sharded splits each expert's matrices across participants.",
            .setter = setters::custom<OrchestrationConfig>(appendExpertTier),
        });
        spec.add({
            .long_name = "--moe-routed-expert-domain",
            .category = "MoE Configuration",
            .value_label = "<spec>",
            .description = "Define an expert compute domain: name=devices[;scope=auto|single|rank-local|node-local][;backend=type][;expert_compute=auto|apportioned|replicated|tensor-sharded|gate-up-owned-down-columns][;expert_phase=uniform|prefill-apportioned-decode-replicated][;expert_decode_assignment=policy][;expert_prefill_assignment=policy][;owner=N][;ranks=0,0,1]. apportioned distributes whole experts; tensor-sharded splits each expert's matrices across participants. Defaults: inventory-bound scope/collective, inherited automatic compute and static row assignment. Prefer --expert-tier to also declare priority.",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    ensureMoERoutedExpertPlacementPlan(c)->domains.push_back(parseMoERoutedExpertDomainSpec(v));
                }),
        });
        spec.add({
            .long_name = "--moe-routed-expert-tier",
            .category = "MoE Configuration",
            .value_label = "<spec>",
            .description = "Define a routed-expert placement tier: \"name@domain;priority=N[;max-experts-per-layer=N][;memory-mb=N|auto]\"; the greatest numeric priority is the automatic final-coverage tier",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    ensureMoERoutedExpertPlacementPlan(c)->routed_tiers.push_back(parseMoERoutedExpertTierSpec(v));
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage",
            .category = "MoE Configuration",
            .value_label = "<auto|resident|ssd>",
            .description = "Routed-expert storage tier mode on CPU: auto (default; automatic planner chooses resident when it fits or ssd streaming when routed experts spill RAM), resident (strictly resident in RAM; never auto-spills), or ssd (stream routed experts from GGUF into a PMA-bounded RAM cache with predictive prefetch)",
            .valid_values = {"auto", "resident", "ssd"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v == "auto")
                        c.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::Automatic;
                    else if (v == "resident")
                        c.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::Resident;
                    else if (v == "ssd")
                        c.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
                    else
                        throw std::invalid_argument("--moe-expert-storage requires auto, resident, or ssd");
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage-cache-mb",
            .category = "MoE Configuration",
            .value_label = "<MiB>",
            .description = "Optional hard RAM ceiling in MiB for the SSD-backed routed-expert cache (0 = auto-size from remaining admitted PMA RAM)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    const auto mb = parseNonNegativeSizeTValue(v, "--moe-expert-storage-cache-mb");
                    constexpr std::size_t mib = 1024u * 1024u;
                    if (mb > std::numeric_limits<std::size_t>::max() / mib)
                        throw std::invalid_argument("--moe-expert-storage-cache-mb overflows bytes");
                    c.moe_expert_storage_policy.cache_budget_bytes = mb * mib;
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage-cache-bytes",
            .category = "MoE Configuration",
            .value_label = "<bytes>",
            .description = "Optional hard RAM ceiling in bytes for the SSD-backed routed-expert cache (0 = auto-size from remaining admitted PMA RAM)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_expert_storage_policy.cache_budget_bytes =
                        parseNonNegativeSizeTValue(v, "--moe-expert-storage-cache-bytes");
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage-cache-slots",
            .category = "MoE Configuration",
            .value_label = "<N>",
            .description = "Optional explicit slot cap for the SSD-backed routed-expert RAM cache (0 = bounded by RAM budget)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.moe_expert_storage_policy.max_cached_experts =
                        parseNonNegativeSizeTValue(v, "--moe-expert-storage-cache-slots");
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage-io-threads",
            .category = "MoE Configuration",
            .value_label = "<N>",
            .description = "Async I/O and repack worker threads for SSD-backed routed experts (default: 2)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    const auto n = parseNonNegativeSizeTValue(v, "--moe-expert-storage-io-threads");
                    if (n < 1 || n > 32)
                        throw std::invalid_argument("--moe-expert-storage-io-threads must be in [1, 32]");
                    c.moe_expert_storage_policy.io_threads = static_cast<int>(n);
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage-direct-io",
            .category = "MoE Configuration",
            .value_label = "<on|off>",
            .description = "Prefer O_DIRECT for GGUF routed-expert reads (default: on; falls back automatically to pread+POSIX_FADV_DONTNEED if unsupported)",
            .valid_values = {"on", "off"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v == "on") c.moe_expert_storage_policy.use_direct_io = true;
                    else if (v == "off") c.moe_expert_storage_policy.use_direct_io = false;
                    else throw std::invalid_argument("--moe-expert-storage-direct-io requires on or off");
                }),
        });
        spec.add({
            .long_name = "--moe-expert-storage-prefetch",
            .category = "MoE Configuration",
            .value_label = "<all|exact|off>",
            .description = "Predictive prefetch policy for SSD-backed routed experts: all (hash + intra-layer + cross-layer speculative), exact (hash + intra-layer only), or off",
            .valid_values = {"all", "exact", "off"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    if (v == "all") c.moe_expert_storage_policy.prefetch_mode = MoERoutedExpertPrefetchMode::All;
                    else if (v == "exact") c.moe_expert_storage_policy.prefetch_mode = MoERoutedExpertPrefetchMode::ExactOnly;
                    else if (v == "off") c.moe_expert_storage_policy.prefetch_mode = MoERoutedExpertPrefetchMode::Off;
                    else throw std::invalid_argument("--moe-expert-storage-prefetch requires all, exact, or off");
                }),
        });

        // --- Native ngram storage --------------------------------------------
        spec.add({
            .long_name = "--ngram-distribution",
            .category = "Ngram Storage",
            .value_label = "<replicated|fixed-head-sharded>",
            .description = "Explicit native ngram distribution; fixed-head-sharded requires --ngram-storage vram (rank-local GPU TP/PP) or --ngram-storage ram (global CPU TP dividing 16 heads)",
            .valid_values = {"replicated", "fixed-head-sharded"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c,const std::string &v) { c.ngram_table_policy.distribution=parseNgramDistribution(v); }),
        });
        spec.add({
            .long_name = "--ngram-storage",
            .category = "Ngram Storage",
            .value_label = "<auto|vram|ram|mmap|host-adaptive-ram-ssd|gpu-adaptive-vram-ram-ssd>",
            .description = "Ngram storage: auto (unchanged VRAM/RAM/mmap order), explicit whole-tier vram/ram/mmap, host-adaptive-ram-ssd (CPU-owned cache), or gpu-adaptive-vram-ram-ssd (full-main GPU/R1 or homogeneous ConsumerLocal TP2/4/8 with shared local subordinate RAM/SSD; no PP; explicit full-RAM source via --ngram-source-backing ram); host adaptive retains SSD; GPU adaptive retains its declared original source/request scratch and explicit optional ceilings; no runtime fallback",
            .valid_values = {"auto", "vram", "ram", "mmap", "host-adaptive-ram-ssd", "gpu-adaptive-vram-ram-ssd"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.storage = parseNgramStorage(value); }),
        });
        spec.add({
            .long_name = "--ngram-mmap-window-bytes",
            .category = "Ngram Storage",
            .value_label = "<bytes>",
            .description = "Page-aligned bytes per retained ngram SSD mapping (default: 65536)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.window_bytes = parseNonNegativeSizeTValue(value, "--ngram-mmap-window-bytes"); }),
        });
        spec.add({
            .long_name = "--ngram-mmap-window-count",
            .category = "Ngram Storage",
            .value_label = "<count>",
            .description = "Maximum retained ngram SSD mappings (default: 1024); bounds resident cache with window bytes",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.window_count = parseNonNegativeSizeTValue(value, "--ngram-mmap-window-count"); }),
        });

        spec.add({
            .long_name = "--ngram-cache-max-rows",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Maximum optional native RAM cache rows for explicit host-adaptive-ram-ssd; zero permits no RAM slots",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.host_adaptive.maximum_cache_rows = parseNonNegativeSizeTValue(value, "--ngram-cache-max-rows"); }),
        });
        spec.add({
            .long_name = "--ngram-cache-bytes",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Full optional RAM cache payload and metadata byte ceiling; mandatory SSD/request arrays are separate",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.host_adaptive.cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "--ngram-cache-bytes"); }),
        });
        spec.add({
            .long_name = "--ngram-cache-aging-accesses",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Explicit experimental host-cache logical frequency aging interval",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.host_adaptive.policy.aging_accesses = parseNonNegativeSizeTValue(value, "--ngram-cache-aging-accesses"); }),
        });
        spec.add({
            .long_name = "--ngram-cache-protected-numerator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Experimental protected-recency fraction numerator; frequency controls admission only",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.host_adaptive.policy.protected_numerator = parseNonNegativeUint32Value(value, "--ngram-cache-protected-numerator"); }),
        });
        spec.add({
            .long_name = "--ngram-cache-protected-denominator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Positive experimental protected-recency fraction denominator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.host_adaptive.policy.protected_denominator = parseNonNegativeUint32Value(value, "--ngram-cache-protected-denominator"); }),
        });

        // Disjoint fields are independent of option order. Existing host-only
        // --ngram-cache-* never writes the subordinate GPU source arm.
        spec.add({
            .long_name = "--ngram-local-cache-max-rows",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Maximum per-consumer local native hot rows before the declared shared GPU pool; zero explicitly selects combined C0",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value) {
                    auto& local = c.ngram_table_policy.gpu_adaptive.local_hot_cache;
                    if (!local) local.emplace();
                    local->maximum_cache_rows = parseNonNegativeSizeTValue(value, "--ngram-local-cache-max-rows");
                }),
        });
        spec.add({
            .long_name = "--ngram-local-cache-bytes",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Per-consumer local hot payload plus metadata byte ceiling, below frozen model/expert/KV obligations",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value) {
                    auto& local = c.ngram_table_policy.gpu_adaptive.local_hot_cache;
                    if (!local) local.emplace();
                    local->cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "--ngram-local-cache-bytes");
                }),
        });
        spec.add({
            .long_name = "--ngram-local-cache-aging-accesses",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Local hot cache logical-frequency aging interval",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value) {
                    auto& local = c.ngram_table_policy.gpu_adaptive.local_hot_cache;
                    if (!local) local.emplace();
                    local->policy.aging_accesses = parseNonNegativeSizeTValue(value, "--ngram-local-cache-aging-accesses");
                }),
        });
        spec.add({
            .long_name = "--ngram-local-cache-protected-numerator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Local hot cache protected-recency fraction numerator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value) {
                    auto& local = c.ngram_table_policy.gpu_adaptive.local_hot_cache;
                    if (!local) local.emplace();
                    local->policy.protected_numerator = parseNonNegativeUint32Value(value, "--ngram-local-cache-protected-numerator");
                }),
        });
        spec.add({
            .long_name = "--ngram-local-cache-protected-denominator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Positive local hot cache protected-recency fraction denominator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value) {
                    auto& local = c.ngram_table_policy.gpu_adaptive.local_hot_cache;
                    if (!local) local.emplace();
                    local->policy.protected_denominator = parseNonNegativeUint32Value(value, "--ngram-local-cache-protected-denominator");
                }),
        });
        spec.add({
            .long_name = "--ngram-gpu-cache-placement",
            .category = "Ngram Storage", .value_label = "<owners@coordinator>",
            .description = "Storage-only placement: consumer-local or rank:cuda|rocm:ordinal/rows/bytes,...@rank:cuda|rocm:ordinal",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.placement = parseAdaptiveGPUCachePlacement(value); }),
        });
        spec.add({
            .long_name = "--ngram-gpu-cache-max-rows",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Maximum optional native GPU cache rows; zero retains the same explicit GPU/source mode",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.maximum_gpu_cache_rows = parseNonNegativeSizeTValue(value, "--ngram-gpu-cache-max-rows"); }),
        });
        spec.add({
            .long_name = "--ngram-gpu-cache-bytes",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Full optional GPU cache payload and metadata byte ceiling after frozen weights/expert/KV grants",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.gpu_cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "--ngram-gpu-cache-bytes"); }),
        });
        spec.add({
            .long_name = "--ngram-gpu-cache-aging-accesses",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Experimental GPU admission frequency aging interval in original logical-ID order",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.gpu_policy.aging_accesses = parseNonNegativeSizeTValue(value, "--ngram-gpu-cache-aging-accesses"); }),
        });
        spec.add({
            .long_name = "--ngram-gpu-cache-protected-numerator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Experimental GPU protected-recency fraction numerator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.gpu_policy.protected_numerator = parseNonNegativeUint32Value(value, "--ngram-gpu-cache-protected-numerator"); }),
        });
        spec.add({
            .long_name = "--ngram-gpu-cache-protected-denominator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Positive experimental GPU protected-recency fraction denominator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.gpu_policy.protected_denominator = parseNonNegativeUint32Value(value, "--ngram-gpu-cache-protected-denominator"); }),
        });
        spec.add({
            .long_name = "--ngram-source-backing",
            .category = "Ngram Storage", .value_label = "<ssd|ram>",
            .description = "GPU-adaptive original source: ssd uses bounded mappings and optional RAM cache; ram owns the complete native table once and forbids redundant RAM cache ceilings; no fallback",
            .valid_values = {"ssd", "ram"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.source_backing = value=="ssd"?AdaptiveImmutableRowBacking::SSD:value=="ram"?AdaptiveImmutableRowBacking::RAM:throw std::invalid_argument("--ngram-source-backing requires ssd or ram"); }),
        });
        spec.add({
            .long_name = "--ngram-source-cache-max-rows",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Maximum optional subordinate CPU RAM cache rows for explicit gpu-adaptive-vram-ram-ssd",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.host.maximum_cache_rows = parseNonNegativeSizeTValue(value, "--ngram-source-cache-max-rows"); }),
        });
        spec.add({
            .long_name = "--ngram-source-cache-bytes",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Full optional subordinate CPU cache payload and metadata ceiling; mandatory SSD/channel/request scratch is separate",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.host.cache_physical_byte_limit = parseNonNegativeSizeTValue(value, "--ngram-source-cache-bytes"); }),
        });
        spec.add({
            .long_name = "--ngram-source-cache-aging-accesses",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Experimental subordinate CPU admission frequency aging interval",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.host.policy.aging_accesses = parseNonNegativeSizeTValue(value, "--ngram-source-cache-aging-accesses"); }),
        });
        spec.add({
            .long_name = "--ngram-source-cache-protected-numerator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Experimental subordinate CPU protected-recency fraction numerator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.host.policy.protected_numerator = parseNonNegativeUint32Value(value, "--ngram-source-cache-protected-numerator"); }),
        });
        spec.add({
            .long_name = "--ngram-source-cache-protected-denominator",
            .category = "Ngram Storage", .value_label = "<count>",
            .description = "Positive experimental subordinate CPU protected-recency fraction denominator",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                { c.ngram_table_policy.gpu_adaptive.host.policy.protected_denominator = parseNonNegativeUint32Value(value, "--ngram-source-cache-protected-denominator"); }),
        });

        // --- Precision -------------------------------------------------------
        spec.add({
            .long_name = "--activation-precision",
            .aliases = {"--activation-prec", "--act-prec"},
            .category = "Precision",
            .value_label = "<type>",
            .description = "Model activation precision: fp32 only (other modes are unimplemented)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    requireImplementedActivationPrecision(v);
                    c.activation_precision = "fp32";
                }),
        });
        // --kv-cache-precision accepts many short aliases; normalise to
        // lowercase and validate against the full alias list.
        spec.add({
            .long_name = "--kv-cache-precision",
            .aliases = {"--kv-prec"},
            .category = "Precision",
            .value_label = "<type>",
            .description = "KV cache precision: auto (default), fp32, fp16, q8_1, q16_1, tq4, tq "
                           "(short aliases: f32, f16, q8, q16, i16)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                {
                    std::string lower = toLower(value);
                    static const std::set<std::string> valid_precisions = {
                        "auto", "fp32", "f32", "fp16", "f16",
                        "q8_1", "q8", "q81",
                        "q16_1", "q16", "q161",
                        "i16", "int16", "tq4", "tq"};
                    if (valid_precisions.find(lower) == valid_precisions.end())
                    {
                        throw std::invalid_argument(
                            "Invalid value for --kv-cache-precision: '" + value +
                            "' (valid: auto, fp32, fp16, q8_1, q16_1, tq4, tq)");
                    }
                    c.kv_cache_precision = lower;
                }),
        });
        spec.add({
            .long_name = "--tp-allreduce-precision",
            .aliases = {"--allreduce-precision"},
            .category = "Precision",
            .value_label = "<type>",
            .description = "Native GPU TP sum precision: fp16 (global dense/MoE default), fp32, bf16; auto/schema use the global default",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &value)
                {
                    std::string lower = toLower(value);
                    static const std::set<std::string> valid_precisions = {
                        "auto", "schema", "default", "off", "fp32", "f32", "fp16", "f16", "bf16"};
                    if (valid_precisions.find(lower) == valid_precisions.end())
                    {
                        throw std::invalid_argument(
                            "Invalid value for --tp-allreduce-precision: '" + value +
                            "' (valid: auto, schema, fp32, fp16, bf16)");
                    }
                    if (lower == "f32")
                        lower = "fp32";
                    else if (lower == "f16")
                        lower = "fp16";
                    c.tp_allreduce_precision_override = lower;
                }),
        });

        // --- Prefix Cache ----------------------------------------------------
        spec.add({
            .long_name = "--prefix-cache",
            .category = "Prefix Cache",
            .description = "Enable cross-request prefix-state caching (default)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.prefix_cache.enabled = true;
                }),
        });
        spec.add({
            .long_name = "--no-prefix-cache",
            .category = "Prefix Cache",
            .description = "Disable cross-request prefix-state caching",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.prefix_cache.enabled = false;
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-storage",
            .category = "Prefix Cache",
            .value_label = "<mode>",
            .description = "Prefix cache storage: device, ram, disk or tiered (see the README storage table). Use --no-prefix-cache to disable caching.",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    // The setter validates instead of valid_values so that
                    // 'disabled' gets its precise --no-prefix-cache refusal.
                    auto parsed = parsePrefixCacheStorageMode(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --prefix-cache-storage: '" + v +
                            "' (valid: device, ram, disk, tiered)");
                    }
                    c.prefix_cache.storage_mode = *parsed;
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-block-size",
            .category = "Prefix Cache",
            .value_label = "<n>",
            .description = "Prefix cache block size in tokens, which is the page size of a shared KV pool (default: 64; a power of two >= 16 on a CUDA GPU)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.prefix_cache.block_size = std::stoi(v);
                    if (c.prefix_cache.block_size <= 0)
                    {
                        throw std::invalid_argument("--prefix-cache-block-size must be > 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-vram-budget-mb",
            .category = "Prefix Cache",
            .value_label = "<mb>",
            .description = "Prefix cache device-hot budget in MiB (default: 256)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.prefix_cache.device_budget_bytes = parseMegabytesToBytes(v, "--prefix-cache-vram-budget-mb");
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-ram-budget-mb",
            .category = "Prefix Cache",
            .value_label = "<mb>",
            .description = "Prefix cache RAM budget in MiB (default: 4096)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.prefix_cache.ram_budget_bytes = parseMegabytesToBytes(v, "--prefix-cache-ram-budget-mb");
                    c.prefix_cache.ram_budget_authored = true;
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-disk-budget-mb",
            .category = "Prefix Cache",
            .value_label = "<mb>",
            .description = "Prefix cache disk budget in MiB (default: 32768)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.prefix_cache.disk_budget_bytes = parseMegabytesToBytes(v, "--prefix-cache-disk-budget-mb");
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-disk-dir",
            .category = "Prefix Cache",
            .value_label = "<path>",
            .description = "Prefix cache disk directory (default: $HOME/.llaminar/kvcache)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.prefix_cache.disk_dir = v;
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-terminal-state",
            .category = "Prefix Cache",
            .value_label = "<mode>",
            .description = "Keep the terminal state of cached prefixes: on (default) or off",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    // Validated here, not via valid_values, so the retired
                    // auto/always get their precise pointer to 'on'.
                    auto parsed = parsePrefixCacheTerminalStateMode(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --prefix-cache-terminal-state: '" + v +
                            "' (valid: on, off)");
                    }
                    c.prefix_cache.terminal_state = *parsed;
                }),
        });
        spec.add({
            .long_name = "--prefix-cache-moe-policy",
            .category = "Prefix Cache",
            .value_label = "<policy>",
            .description = "MoE prefix policy: disabled, placement-fingerprint, invalidate-on-rebalance",
            .valid_values = {"disabled", "placement-fingerprint", "invalidate-on-rebalance"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto parsed = parsePrefixCacheMoEPolicy(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --prefix-cache-moe-policy: '" + v +
                            "' (valid: disabled, placement-fingerprint, invalidate-on-rebalance)");
                    }
                    c.prefix_cache.moe_policy = *parsed;
                }),
        });

        // --- MTP -------------------------------------------------------------
        spec.add({
            .long_name = "--mtp-model",
            .category = "MTP",
            .value_label = "<GGUF>",
            .description = "Explicit shared predictor GGUF paired with --model; validated even with --no-mtp",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &path) { c.shared_predictor.emplace(path); }),
        });
        spec.add({
            .long_name = "--mtp",
            .category = "MTP",
            .description = "Require learned MTP heads (default: auto-enable complete GGUF heads with dynamic depth)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.mtp.enabled = true;
                    c.mtp_activation_policy = MTPActivationPolicy::Enabled;
                }),
        });
        spec.add({
            .long_name = "--no-mtp",
            .category = "MTP",
            .description = "Disable speculative decoding, including on GGUFs with learned MTP heads",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    c.mtp.enabled = false;
                    c.mtp_activation_policy = MTPActivationPolicy::Disabled;
                }),
        });
        spec.add({
            .long_name = "--mtp-draft-tokens",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Number of MTP draft tokens to propose (default: 1)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.draft_tokens = std::stoi(v);
                    if (c.mtp.draft_tokens <= 0)
                    {
                        throw std::invalid_argument("--mtp-draft-tokens must be > 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-graph-capacity-draft-tokens",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Retained MTP graph/arena draft capacity; 0 derives from the execution-policy maximum",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.graph_capacity_draft_tokens = std::stoi(v);
                    if (c.mtp.graph_capacity_draft_tokens < 0)
                    {
                        throw std::invalid_argument(
                            "--mtp-graph-capacity-draft-tokens must be >= 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-draft-diet",
            .category = "MTP",
            .value_label = "<mode>",
            .description = "Track 77 zero-ULP-target draft diet preset (full|auto|custom)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    const auto parsed = parseMTPDraftDietMode(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --mtp-draft-diet: '" + v + "' (valid: full, auto, custom)");
                    }
                    if (!c.mtp_draft_diet)
                        c.mtp_draft_diet.emplace();
                    c.mtp_draft_diet->mode = *parsed;
                }),
        });
        spec.add({
            .long_name = "--mtp-draft-head",
            .category = "MTP",
            .value_label = "<mode>",
            .description = "Track 77 draft M=1 LMHead mode (native|unrefined-q4|shortlist32k|shortlist64k|shortlist16k)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    int implied_shortlist = 0;
                    const auto parsed = parseMTPDraftHeadMode(v, &implied_shortlist);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --mtp-draft-head: '" + v +
                            "' (valid: native, unrefined-q4, shortlist32k, shortlist64k, shortlist16k)");
                    }
                    if (!c.mtp_draft_diet)
                        c.mtp_draft_diet.emplace();
                    if (c.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                        c.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                    c.mtp_draft_diet->head_mode = *parsed;
                    if (implied_shortlist > 0)
                        c.mtp_draft_diet->shortlist_size = implied_shortlist;
                }),
        });
        spec.add({
            .long_name = "--mtp-draft-q4-predictor",
            .category = "MTP",
            .description = "Track 77 Lever C: repack external MTP predictor Q8_0 matrices to Q4_0 once at load",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    if (!c.mtp_draft_diet)
                        c.mtp_draft_diet.emplace();
                    if (c.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                        c.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                    c.mtp_draft_diet->repack_predictor_q4_0 = true;
                }),
        });
        spec.add({
            .long_name = "--mtp-draft-top-k",
            .category = "MTP",
            .value_label = "<k>",
            .description = "Track 77 Lever C: draft-only MoE routed expert count (0=model default, or 1..16)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    const int k = std::stoi(v);
                    if (k < 0 || k > kMaxMTPDraftPredictorTopK)
                    {
                        throw std::invalid_argument(
                            "--mtp-draft-top-k must be 0 or in [1, 16]");
                    }
                    if (!c.mtp_draft_diet)
                        c.mtp_draft_diet.emplace();
                    if (c.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                        c.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                    c.mtp_draft_diet->predictor_top_k = k;
                }),
        });
        spec.add({
            .long_name = "--mtp-draft-shortlist-size",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Track 77 Lever B: offline frequent-token prefix width for shortlisted draft LMHead (>= 1024)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    const int sz = std::stoi(v);
                    if (sz < kMinMTPDraftShortlistSize)
                    {
                        throw std::invalid_argument(
                            "--mtp-draft-shortlist-size must be >= 1024");
                    }
                    if (!c.mtp_draft_diet)
                        c.mtp_draft_diet.emplace();
                    if (c.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                        c.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                    c.mtp_draft_diet->shortlist_size = sz;
                }),
        });
        spec.add({
            .long_name = "--no-mtp-draft-prompt-tokens",
            .category = "MTP",
            .description = "Disable prompt-active token augmentation in shortlisted draft LMHead (diagnostic)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &)
                {
                    if (!c.mtp_draft_diet)
                        c.mtp_draft_diet.emplace();
                    if (c.mtp_draft_diet->mode == MTPDraftDietMode::Full)
                        c.mtp_draft_diet->mode = MTPDraftDietMode::Custom;
                    c.mtp_draft_diet->include_prompt_tokens = false;
                }),
        });
        spec.add({
            .long_name = "--mtp-verify-mode",
            .category = "MTP",
            .value_label = "<mode>",
            .description = "MTP verification mode: speculative-sampling (default; includes greedy requests), greedy (greedy requests only)",
            .valid_values = {"greedy", "speculative-sampling"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto parsed = parseMTPVerifyMode(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --mtp-verify-mode: '" + v +
                            "' (valid: greedy, speculative-sampling)");
                    }
                    c.mtp.verify_mode = *parsed;
                }),
        });
        spec.add({
            .long_name = "--mtp-sidecar-dense-policy",
            .category = "MTP",
            .value_label = "<policy>",
            .description = "MTP predictor dense/KV placement: auto (QFN multi-GPU tensor-parallel, otherwise replicated), tensor-parallel, or replicated-per-participant",
            .valid_values = {"auto", "tensor-parallel", "replicated-per-participant"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto parsed = parseMTPSidecarDensePolicy(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --mtp-sidecar-dense-policy: '" + v +
                            "' (valid: auto, tensor-parallel, replicated-per-participant)");
                    }
                    c.mtp.sidecar_dense_policy = *parsed;
                }),
        });
        spec.add({
            .long_name = "--mtp-terminal-head-policy",
            .category = "MTP",
            .value_label = "<policy>",
            .description = "MTP final norm/LM-head placement: auto (CPU vocabulary-sharded, GPU mirrored), vocabulary-sharded, or mirrored-full-vocabulary",
            .valid_values = {"auto", "vocabulary-sharded", "mirrored-full-vocabulary"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto parsed = parseMTPTerminalHeadPolicy(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --mtp-terminal-head-policy: '" + v +
                            "' (valid: auto, vocabulary-sharded, mirrored-full-vocabulary)");
                    }
                    c.mtp.terminal_head_policy = *parsed;
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-policy",
            .category = "MTP",
            .value_label = "<mode>",
            .description = "MTP draft-depth policy: fixed, observe, dynamic (default: dynamic)",
            .valid_values = {"fixed", "observe", "dynamic"},
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    auto parsed = parseMTPDepthPolicyMode(v);
                    if (!parsed)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --mtp-depth-policy: '" + v +
                            "' (valid: fixed, observe, dynamic)");
                    }
                    c.mtp.depth_policy.mode = *parsed;
                }),
        });
        spec.add({
            .long_name = "--mtp-min-draft-tokens",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Minimum MTP draft depth for observe/dynamic depth policy; 0 allows adaptive bypass",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.min_depth = std::stoi(v);
                    if (c.mtp.depth_policy.min_depth < 0)
                    {
                        throw std::invalid_argument("--mtp-min-draft-tokens must be >= 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-initial-draft-tokens",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Initial MTP draft depth for observe/dynamic depth policy; 0 derives from policy defaults",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.initial_depth = std::stoi(v);
                    if (c.mtp.depth_policy.initial_depth < 0)
                    {
                        throw std::invalid_argument("--mtp-initial-draft-tokens must be >= 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-max-draft-tokens",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Maximum MTP draft depth for observe/dynamic policy (default: full supported range, 15)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.max_depth = std::stoi(v);
                    if (c.mtp.depth_policy.max_depth <= 0)
                    {
                        throw std::invalid_argument("--mtp-max-draft-tokens must be > 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-window",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Verifier decision window for observe/dynamic MTP depth policy",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.window_size = std::stoi(v);
                    if (c.mtp.depth_policy.window_size <= 0)
                    {
                        throw std::invalid_argument("--mtp-depth-window must be > 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-min-samples",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Minimum verifier samples before observe/dynamic MTP depth decisions",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.min_samples = std::stoi(v);
                    if (c.mtp.depth_policy.min_samples <= 0)
                    {
                        throw std::invalid_argument("--mtp-depth-min-samples must be > 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-cooldown",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Decode-step cooldown after an adaptive MTP depth update",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.cooldown_steps = std::stoi(v);
                    if (c.mtp.depth_policy.cooldown_steps < 0)
                    {
                        throw std::invalid_argument("--mtp-depth-cooldown must be >= 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-promote-full-accept",
            .category = "MTP",
            .value_label = "<f>",
            .description = "Full-depth accept-rate threshold for adaptive MTP depth promotion",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.promote_full_accept_rate = std::stod(v);
                    if (c.mtp.depth_policy.promote_full_accept_rate < 0.0 ||
                        c.mtp.depth_policy.promote_full_accept_rate > 1.0)
                    {
                        throw std::invalid_argument("--mtp-depth-promote-full-accept must be in [0, 1]");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-promote-windows",
            .category = "MTP",
            .value_label = "<n>",
            .description = "Consecutive promotable windows required before adaptive MTP depth promotion",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.promote_consecutive_windows = std::stoi(v);
                    if (c.mtp.depth_policy.promote_consecutive_windows <= 0)
                    {
                        throw std::invalid_argument("--mtp-depth-promote-windows must be > 0");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-demote-zero-accept",
            .category = "MTP",
            .value_label = "<auto|f>",
            .description = "Zero-accept demotion threshold (default auto: continuation-card profile; explicit [0,1] overrides)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.demote_zero_accept_rate = parseMTPZeroAcceptDemotionRate(v);
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-demote-acceptance",
            .category = "MTP",
            .value_label = "<f>",
            .description = "Draft-token acceptance-rate threshold for adaptive MTP depth demotion",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.demote_acceptance_rate = std::stod(v);
                    if (c.mtp.depth_policy.demote_acceptance_rate < 0.0 ||
                        c.mtp.depth_policy.demote_acceptance_rate > 1.0)
                    {
                        throw std::invalid_argument("--mtp-depth-demote-acceptance must be in [0, 1]");
                    }
                }),
        });
        spec.add({
            .long_name = "--mtp-depth-generated-policy",
            .category = "MTP",
            .value_label = "<bool>",
            .description = "Use the generated dynamic MTP depth policy table",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.mtp.depth_policy.use_generated_policy = parseBoolValue(v);
                }),
        });

        // --- Heterogeneous Mode ----------------------------------------------
        spec.add({
            .long_name = "--cpu-fraction",
            .category = "Heterogeneous Mode",
            .value_label = "<f>",
            .description = "CPU compute fraction (0.0-1.0, default: 0.2)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    try
                    {
                        c.cpu_compute_fraction = std::stof(v);
                    }
                    catch (const std::exception &)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --cpu-fraction: '" + v + "'");
                    }
                    if (c.cpu_compute_fraction < 0.0f || c.cpu_compute_fraction > 1.0f)
                        throw std::invalid_argument(
                            "--cpu-fraction must be between 0.0 and 1.0");
                }),
        });
        spec.add({
            .long_name = "--min-layers-per-domain",
            .category = "Heterogeneous Mode",
            .value_label = "<n>",
            .description = "Minimum layers per domain (default: 2)",
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    try
                    {
                        c.min_layers_per_domain = std::stoi(v);
                    }
                    catch (const std::exception &)
                    {
                        throw std::invalid_argument(
                            "Invalid value for --min-layers-per-domain: '" + v + "'");
                    }
                    if (c.min_layers_per_domain < 1)
                        throw std::invalid_argument(
                            "--min-layers-per-domain must be >= 1");
                }),
        });

        // --- Verbosity -------------------------------------------------------
        spec.add({
            .short_name = "-v",
            .category = "Verbosity",
            .description = "Increase verbosity (-v, -vv, -vvv)",
            .setter = setters::incrementInt(&OrchestrationConfig::verbose_level, 3),
        });
        spec.add({
            .short_name = "-vv",
            .category = "Verbosity",
            .description = "Shorthand for verbosity level 2 (DEBUG)",
            .setter = setters::assignIntLiteral(&OrchestrationConfig::verbose_level, 2),
        });
        spec.add({
            .short_name = "-vvv",
            .category = "Verbosity",
            .description = "Shorthand for verbosity level 3 (TRACE)",
            .setter = setters::assignIntLiteral(&OrchestrationConfig::verbose_level, 3),
        });
        spec.add({
            .short_name = "-h",
            .long_name = "--help",
            .category = "Verbosity",
            .description = "Show this help message",
            .setter = setters::assignBoolTrue(&OrchestrationConfig::show_help),
        });

        // =====================================================================
        // Not yet implemented (parsed for back-compat, rendered in NYI section)
        // =====================================================================
        spec.add({
            .long_name = "--fused-attention",
            .category = "Fused Attention",
            .description = "Superseded by --fused-attention-backend",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::use_fused_attention),
        });
        spec.add({
            .long_name = "--shard-weights",
            .category = "Tensor Parallelism",
            .description = "Weight sharding is automatic based on TP",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::shard_weights),
        });
        spec.add({
            .long_name = "--no-shard-weights",
            .category = "Tensor Parallelism",
            .description = "Weight sharding is automatic based on TP",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::disable_weight_sharding),
        });
        spec.add({
            .long_name = "--heterogeneous",
            .category = "Heterogeneous Mode",
            .description = "No-op; use --define-domain for heterogeneous setups",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::heterogeneous_mode),
        });
        spec.add({
            .long_name = "--no-gpu-tp",
            .category = "Heterogeneous Mode",
            .description = "No-op under the current heterogeneous path",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::disable_gpu_tp),
        });
        spec.add({
            .long_name = "--no-cpu-tp",
            .category = "Heterogeneous Mode",
            .description = "No-op under the current heterogeneous path",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::disable_cpu_tp),
        });
        spec.add({
            .long_name = "--tp-local",
            .category = "Tensor Parallelism",
            .value_label = "<degree>",
            .description = "Hybrid-TP local subdegree (not yet consumed)",
            .not_yet_implemented = true,
            .setter = setters::parseInt(&OrchestrationConfig::tp_local_degree, "--tp-local"),
        });
        spec.add({
            .long_name = "--tp-global",
            .category = "Tensor Parallelism",
            .value_label = "<degree>",
            .description = "Hybrid-TP global subdegree (not yet consumed)",
            .not_yet_implemented = true,
            .setter = setters::parseInt(&OrchestrationConfig::tp_global_degree, "--tp-global"),
        });
        spec.add({
            .long_name = "--cpu-layers",
            .category = "Layer Placement",
            .value_label = "<n>",
            .description = "Legacy layer-placement; use --pp-stage with CPU domains",
            .not_yet_implemented = true,
            .setter = setters::parseInt(&OrchestrationConfig::cpu_layers, "--cpu-layers"),
        });
        spec.add({
            .long_name = "--cpu-layers-first",
            .category = "Layer Placement",
            .description = "Legacy layer-placement; use --pp-stage with CPU domains",
            .not_yet_implemented = true,
            .setter = setters::assignBoolTrue(&OrchestrationConfig::cpu_layers_first),
        });
        spec.add({
            .long_name = "--max-gpu-memory",
            .category = "Memory Constraints",
            .value_label = "<mb>",
            .description = "Legacy DeviceOrchestrator is inactive",
            .not_yet_implemented = true,
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.max_gpu_memory_mb = std::stoull(v);
                }),
        });
        spec.add({
            .long_name = "--max-cpu-memory",
            .category = "Memory Constraints",
            .value_label = "<mb>",
            .description = "Legacy DeviceOrchestrator is inactive",
            .not_yet_implemented = true,
            .setter = setters::custom<OrchestrationConfig>(
                [](OrchestrationConfig &c, const std::string &v)
                {
                    c.max_cpu_memory_mb = std::stoull(v);
                }),
        });
        spec.add({
            .long_name = "--topology",
            .category = "Topology",
            .value_label = "<spec>",
            .description = "Tree parsing not yet wired into runner",
            .not_yet_implemented = true,
            .setter = setters::assignString(&OrchestrationConfig::topology_string),
        });
        spec.add({
            .long_name = "--topology-file",
            .category = "Topology",
            .value_label = "<path>",
            .description = "Tree parsing not yet wired into runner",
            .not_yet_implemented = true,
            .setter = setters::assignString(&OrchestrationConfig::topology_file_path),
        });

        return spec;
    }

    // =========================================================================
    // parseArgs
    // =========================================================================

    OrchestrationConfig OrchestrationConfigParser::parseArgs(int argc, char **argv)
    {
        return parseCommandArgs(argc, argv, {});
    }

    OrchestrationConfig OrchestrationConfigParser::parseCommandArgs(
        int argc, char **argv, const CliSpec<OrchestrationConfig> &options)
    {
        // One table owns all runtime semantics. Command extensions may add
        // output controls, never replace an existing name or its setter.
        static const CliSpec<OrchestrationConfig> shared_spec = buildSpec();
        auto spec = shared_spec;
        spec.extend(options);
        // Convert argc/argv into a vector for ergonomic iteration.
        std::vector<std::string> args;
        args.reserve(static_cast<size_t>(std::max(0, argc - 1)));
        for (int i = 1; i < argc; ++i)
            args.emplace_back(argv[i]);

        for (const auto &arg : args)
            for (const std::string_view removed : {"--batch-size", "--mtp-max-request-batch"})
                if (arg == removed || arg.starts_with(std::string(removed) + "="))
                    throw std::invalid_argument(std::string(removed) + " was removed: use --parallel");

        // First pass: if --config <path> was supplied, load the YAML file as
        // the base config. The second pass (full CLI parse) will override any
        // individual fields specified on the command line.
        // A loaded file settles its own movement capacity.
        OrchestrationConfig config;
        config.moe_rebalance.migration_transfer_slots = kTransferSlotsNotGiven;
        for (size_t i = 0; i < args.size(); ++i)
        {
            if (args[i] == "--config" && i + 1 < args.size())
            {
                config = parseYamlFile(args[i + 1]);
                config.config_file_path = args[i + 1];
                break;
            }
            // Also handle --config=<path>
            static const std::string kPrefix = "--config=";
            if (args[i].compare(0, kPrefix.size(), kPrefix) == 0)
            {
                std::string path = args[i].substr(kPrefix.size());
                if (!path.empty())
                {
                    config = parseYamlFile(path);
                    config.config_file_path = path;
                }
                break;
            }
        }

        // Second pass: apply every flag through the structured spec.
        spec.parse(args, config);
        config.ngram_table_policy.validate();

        // Cross-flag validation that doesn't fit cleanly into per-option setters.
        if (config.heterogeneous_mode && config.disable_gpu_tp && config.disable_cpu_tp)
        {
            throw std::invalid_argument(
                "Cannot use --heterogeneous with both --no-gpu-tp and --no-cpu-tp");
        }

        auto normalize_errors = normalizeMoERoutedExpertPlacementDomains(config);
        if (!normalize_errors.empty())
        {
            throw std::invalid_argument(formatMoERoutedExpertPlacementValidationErrors(normalize_errors));
        }

        settleMovementCapacity(config);

        auto overlay_errors = validateMoERoutedExpertPlacementConfig(config);
        if (!overlay_errors.empty())
        {
            throw std::invalid_argument(formatMoERoutedExpertPlacementValidationErrors(overlay_errors));
        }

        publishOrchestrationStartupPolicy(config);
        return config;
    }

    // =========================================================================
    // parseYamlFile
    // =========================================================================

    OrchestrationConfig OrchestrationConfigParser::parseYamlFile(const std::string &path)
    {
        std::ifstream file(path);
        if (!file.is_open())
        {
            throw std::invalid_argument("Failed to open config file: " + path);
        }

        std::stringstream buffer;
        buffer << file.rdbuf();
        return parseYamlString(buffer.str());
    }

    // =========================================================================
    // parseYamlString
    // =========================================================================

    OrchestrationConfig OrchestrationConfigParser::parseYamlString(const std::string &yaml)
    {
        // Generated documents share the same public --config entry point as
        // authored YAML. A malformed document must never be retried as YAML.
        const auto first = yaml.find_first_not_of(" \t\r\n");
        if (first != std::string::npos && yaml[first] == '{')
        {
            auto config = deserializeOrchestrationConfig(yaml);
            requireImplementedActivationPrecision(config.activation_precision);
            const auto errors = normalizeMoERoutedExpertPlacementDomains(config);
            if (!errors.empty())
                throw std::invalid_argument(formatMoERoutedExpertPlacementValidationErrors(errors));
            publishOrchestrationStartupPolicy(config);
            return config;
        }
        OrchestrationConfig config;
        config.moe_rebalance.migration_transfer_slots = kTransferSlotsNotGiven;

        parseMoERoutedExpertPlacementYamlBlock(yaml, config);

        // Simple line-by-line YAML parser (sufficient for our flat structure)
        // For production, consider using a proper YAML library like yaml-cpp

        std::istringstream stream(yaml);
        std::string line;
        std::string current_section;
        bool skipping_moe_block = false;

        while (std::getline(stream, line))
        {
            std::string trimmed = trim(line);

            // Skip empty lines and comments
            if (trimmed.empty() || trimmed[0] == '#')
            {
                continue;
            }

            const size_t indent = leadingWhitespace(line);
            if (skipping_moe_block)
            {
                if (indent > 0)
                {
                    continue;
                }
                skipping_moe_block = false;
            }

            // A top-level scalar ends the previous YAML section. Without this
            // edge, `model_path` after `mtp:` is misread as an MTP option.
            if (indent == 0)
                current_section.clear();

            if (indent == 0 && trimmed == "moe_routed_expert_placement:")
            {
                skipping_moe_block = true;
                current_section.clear();
                continue;
            }

            // Minimal YAML list support for named-domain configs:
            // domains:
            //   - "gpu=0:cuda:0;scope=rank_local;owner=0"
            // pp_stages:
            //   - "0=gpu:0-11"
            if (trimmed.rfind("-", 0) == 0)
            {
                if (current_section == "planning")
                    throw std::invalid_argument("Planning filters use named comma-separated scalar values, not anonymous list items");
                std::string item = trim(trimmed.substr(1));
                if (item.size() >= 2 &&
                    ((item.front() == '"' && item.back() == '"') ||
                     (item.front() == '\'' && item.back() == '\'')))
                {
                    item = item.substr(1, item.size() - 2);
                }

                if (current_section == "domains")
                {
                    auto domain = DomainDefinition::tryParse(item);
                    if (domain)
                    {
                        config.domain_definitions.push_back(*domain);
                    }
                    continue;
                }
                if (current_section == "expert_tiers")
                {
                    appendExpertTier(config, item);
                    continue;
                }
                if (current_section == "pp_stages")
                {
                    auto stage = PPStageDefinition::tryParse(item);
                    if (stage)
                    {
                        config.pp_stage_definitions.push_back(*stage);
                    }
                    continue;
                }
            }

            // Check for section headers
            if (trimmed.back() == ':' && trimmed.find(':') == trimmed.size() - 1)
            {
                if (current_section == "planning" && indent > 0)
                    throw std::invalid_argument("Planning options require a nonempty scalar value: " + trimmed);
                current_section = trimmed.substr(0, trimmed.size() - 1);
                continue;
            }

            // Parse key: value pairs
            size_t colon_pos = trimmed.find(':');
            if (colon_pos == std::string::npos)
            {
                continue;
            }

            std::string key = trim(trimmed.substr(0, colon_pos));
            std::string value = trim(trimmed.substr(colon_pos + 1));

            // Remove quotes if present
            if (value.size() >= 2 &&
                ((value.front() == '"' && value.back() == '"') ||
                 (value.front() == '\'' && value.back() == '\'')))
            {
                value = value.substr(1, value.size() - 2);
            }

            const std::string normalized_section = normalizeToken(current_section);
            const std::string normalized_key = normalizeToken(key);
            if (normalized_section == "planning")
            {
                applyPlanningYamlKey(config, normalized_key, value);
                continue;
            }
            if (normalized_section == "moe")
            {
                applyMoEYamlKey(config, normalized_key, value);
                continue;
            }
            if (normalized_section == "ngram")
            {
                applyNgramYamlKey(config, normalized_key, value);
                continue;
            }
            if (normalized_section == "prefix_cache")
            {
                applyPrefixCacheYamlKey(config, normalized_key, value);
                continue;
            }
            if (normalized_section == "paged_kv_tiers")
                throw std::invalid_argument(
                    "YAML section paged_kv_tiers was removed: the KV pool is sized by "
                    "prefix_cache (ram_budget_mb, disk_budget_mb, disk_dir, storage)");
            if (normalized_section == "mtp")
            {
                applyMTPYamlKey(config, normalized_key, value);
                continue;
            }

            // Map YAML keys to config fields
            if (key == "model_path" || key == "model")
            {
                config.model_path = value;
            }
            else if (key == "max_seq_len" || key == "context_length")
            {
                config.max_seq_len = parsePositiveIntValue(value, key);
            }
            else if (normalized_key == "prefill_max_bucket_size")
            {
                config.prefill_max_bucket_size = parsePositiveIntValue(value, key);
            }
            else if (key == "deterministic")
            {
                config.deterministic = parseBoolValue(value);
                if (config.deterministic) config.temperature = 0.0f;
            }
            else if (key == "parallel")
            {
                config.parallel = parsePositiveIntValue(value, key);
            }
            else if (key == "serving_resident_slots" || key == "serving_response_leases" ||
                     key == "serving_queue_capacity" || key == "batch_size")
            {
                throw std::invalid_argument("YAML key " + key + " was removed: use parallel");
            }
            else if (key == "hostfile" || key == "mpi_hostfile")
            {
                config.hostfile = value;
            }
            else if (key == "mpi_procs")
            {
                config.mpi_procs = parseNonNegativeIntValue(value, key);
            }
            else if (key == "scatter_weights")
            {
                const std::string lower = toLower(value);
                if (lower == "auto") config.scatter_weights = ModelWeightScatterMode::Auto;
                else if (lower == "off") config.scatter_weights = ModelWeightScatterMode::Off;
                else throw std::invalid_argument("scatter_weights requires 'auto' or 'off', got: " + value);
            }
            else if (key == "scatter_cache_dir")
            {
                config.scatter_cache_dir = value;
            }
            else if (key == "dry_run")
            {
                config.dry_run = (toLower(value) == "true" || value == "1");
            }
            else if (key == "explain_placement")
            {
                config.explain_placement = (toLower(value) == "true" || value == "1");
            }
            else if (key == "show_topology")
            {
                config.show_topology = (toLower(value) == "true" || value == "1");
            }
            else if (key == "show_numa")
            {
                config.show_numa = (toLower(value) == "true" || value == "1");
            }
            else if (key == "validate_only")
            {
                config.validate_only = (toLower(value) == "true" || value == "1");
            }
            else if (key == "device_mode")
            {
                auto mode = parseDeviceAssignmentMode(value);
                if (mode)
                    config.device_mode = *mode;
            }
            else if (key == "device")
            {
                const std::string lower = toLower(value);
                if (lower == "cpu")
                {
                    config.device_for_this_rank = GlobalDeviceAddress::cpu(0);
                    config.device_for_this_rank_numa_explicit = false;
                    config.cpu_global_tp_all_local = true;
                }
                else if (lower.rfind("cpu:", 0) == 0)
                {
                    try
                    {
                        int numa = std::stoi(value.substr(4));
                        if (numa >= 0)
                        {
                            config.device_for_this_rank = GlobalDeviceAddress::cpu(numa);
                            config.device_for_this_rank_numa_explicit = true;
                            config.cpu_global_tp_all_local = false;
                        }
                    }
                    catch (const std::exception &)
                    {
                        // Keep prior behavior for invalid entries (ignore in config-file parse path)
                    }
                }
                else
                {
                    auto addr = GlobalDeviceAddress::tryParse(value);
                    if (addr)
                    {
                        config.device_for_this_rank = *addr;
                        config.device_for_this_rank_numa_explicit = addr->hasValidNuma();
                        config.cpu_global_tp_all_local = false;
                    }
                }
            }
            else if (key == "tp_degree" || key == "tp")
            {
                config.tp_degree = std::stoi(value);
            }
            else if (key == "tp_scope")
            {
                auto scope = parseTpScope(value);
                if (scope)
                    config.tp_scope = *scope;
            }
            else if (key == "tp_devices")
            {
                // Handle array format [device1, device2]
                std::string devices_str = value;
                if (!devices_str.empty() && devices_str.front() == '[')
                {
                    devices_str = devices_str.substr(1);
                    if (!devices_str.empty() && devices_str.back() == ']')
                    {
                        devices_str = devices_str.substr(0, devices_str.size() - 1);
                    }
                }
                config.tp_devices = parseDeviceList(devices_str);
            }
            else if (key == "tp_weights")
            {
                std::string weights_str = value;
                if (!weights_str.empty() && weights_str.front() == '[')
                {
                    weights_str = weights_str.substr(1);
                    if (!weights_str.empty() && weights_str.back() == ']')
                    {
                        weights_str = weights_str.substr(0, weights_str.size() - 1);
                    }
                }
                config.tp_weights = parseWeightList(weights_str);
            }
            else if (key == "tp_local_degree" || key == "tp_local")
            {
                config.tp_local_degree = std::stoi(value);
            }
            else if (key == "tp_global_degree" || key == "tp_global")
            {
                config.tp_global_degree = std::stoi(value);
            }
            else if (key == "pp_degree" || key == "pp")
            {
                config.pp_degree = std::stoi(value);
            }
            else if (key == "pp_split")
            {
                auto mode = parsePpSplitMode(value);
                if (mode)
                    config.pp_split = *mode;
            }
            else if (key == "cpu_layers")
            {
                config.cpu_layers = std::stoi(value);
            }
            else if (key == "cpu_layers_first")
            {
                config.cpu_layers_first = (toLower(value) == "true" || value == "1");
            }
            else if (key == "backend" || key == "default_backend")
            {
                auto backend = parseCollectiveBackendType(value);
                if (backend)
                    config.default_backend = *backend;
            }
            else if (key == "activation_precision")
            {
                requireImplementedActivationPrecision(value);
                config.activation_precision = "fp32";
            }
            else if (key == "kv_cache_precision")
            {
                config.kv_cache_precision = value;
            }
            else if (key == "tp_allreduce_precision" ||
                     key == "tp_allreduce_precision_override" ||
                     key == "allreduce_precision")
            {
                std::string lower = toLower(value);
                if (lower == "f32")
                    lower = "fp32";
                else if (lower == "f16")
                    lower = "fp16";
                config.tp_allreduce_precision_override = lower;
            }
            else if (normalized_key == "prefix_cache")
            {
                applyPrefixCacheYamlKey(config, normalized_key, value);
            }
            else if (normalized_key.rfind("ngram_", 0) == 0)
            {
                applyNgramYamlKey(config, normalized_key.substr(std::string("ngram_").size()), value);
            }
            else if (normalized_key.rfind("prefix_cache_", 0) == 0)
            {
                applyPrefixCacheYamlKey(config, normalized_key.substr(std::string("prefix_cache_").size()), value);
            }
            else if (normalized_key.rfind("paged_kv_tiers", 0) == 0)
            {
                throw std::invalid_argument(
                    "YAML key " + normalized_key + " was removed: the KV pool is sized by "
                    "prefix_cache (ram_budget_mb, disk_budget_mb, disk_dir, storage)");
            }
            else if (normalized_key == "mtp")
            {
                applyMTPYamlKey(config, normalized_key, value);
            }
            else if (normalized_key.rfind("mtp_", 0) == 0)
            {
                applyMTPYamlKey(config, normalized_key.substr(std::string("mtp_").size()), value);
            }
            else if (normalized_key == "expert_mode" ||
                     normalized_key == "moe_expert_mode")
            {
                throw std::invalid_argument(
                    "Obsolete MoE YAML key '" + key + "'; use "
                    "'routed_expert_compute_policy'");
            }
            else if (normalized_key == "routed_expert_compute_policy")
            {
                config.routed_expert_compute_policy = parseRoutedExpertComputePolicyValue(value);
            }
            else if (normalized_key == "routed_expert_owner_order" ||
                     normalized_key == "moe_routed_expert_owner_order")
            {
                applyRoutedExpertOwnerOrder(config, value);
            }
            else if (normalized_key == "moe_hot_expert_cache")
            {
                config.moe_hot_expert_cache = parseMoEHotExpertCacheValue(value);
            }
            else if (normalized_key == "moe_residency_maintenance")
            {
                config.moe_rebalance.mode = parseMoERebalanceModeValue(value);
            }
            else if (normalized_key == "moe_residency_maintenance_window")
            {
                config.moe_rebalance.window_size = std::stoi(value);
            }
            else if (normalized_key == "moe_residency_maintenance_max_window")
            {
                config.moe_rebalance.max_window_size = std::stoi(value);
            }
            else if (normalized_key == "moe_residency_maintenance_window_growth")
            {
                config.moe_rebalance.window_growth_factor = std::stof(value);
            }
            else if (normalized_key == "moe_migration_payoff_horizon_tokens")
            {
                config.moe_rebalance.migration_payoff_horizon_tokens =
                    parseNonNegativeUint64Value(
                        value,
                        "moe_migration_payoff_horizon_tokens");
            }
            else if (normalized_key ==
                     "moe_migration_transfer_slots")
            {
                config.moe_rebalance.migration_transfer_slots =
                    parsePositiveUint32Value(
                        value,
                        "moe_migration_transfer_slots");
            }
            else if (normalized_key ==
                     "moe_migration_execution_streams")
            {
                config.moe_rebalance.migration_execution_streams =
                    parsePositiveUint32Value(
                        value,
                        "moe_migration_execution_streams");
            }
            else if (normalized_key ==
                     "moe_migration_cycles_per_wave")
            {
                config.moe_rebalance.migration_cycles_per_wave =
                    parsePositiveUint32Value(
                        value,
                        "moe_migration_cycles_per_wave");
            }
            else if (normalized_key ==
                     "moe_routed_prefill_assignment_window_tokens")
            {
                config.moe_routed_prefill.assignment_window_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe_routed_prefill_assignment_window_tokens");
            }
            else if (normalized_key ==
                     "moe_overlay_prefill_segment_rows")
            {
                config.moe_routed_prefill.overlay_segment_rows =
                    parsePositiveIntValue(
                        value,
                        "moe_overlay_prefill_segment_rows");
            }
            else if (normalized_key ==
                     "moe_routed_prefill_least_loaded_min_routed_rows")
            {
                config.moe_routed_prefill.least_loaded_min_routed_rows =
                    parseNonNegativeUint64Value(
                        value,
                        "moe_routed_prefill_least_loaded_min_routed_rows");
            }
            else if (normalized_key == "moe_dynamic_imbalance_threshold_permille")
            {
                config.moe_rebalance.dynamic_imbalance_threshold_per_mille =
                    parseNonNegativeUint32Value(value, "moe_dynamic_imbalance_threshold_permille");
            }
            else if (normalized_key == "moe_dynamic_min_improvement_permille")
            {
                config.moe_rebalance.dynamic_min_improvement_per_mille =
                    parseNonNegativeUint32Value(value, "moe_dynamic_min_improvement_permille");
            }
            else if (normalized_key == "moe_dynamic_max_swaps_per_layer")
            {
                config.moe_rebalance.dynamic_max_swaps_per_layer =
                    parseNonNegativeUint32Value(value, "moe_dynamic_max_swaps_per_layer");
            }
            else if (normalized_key == "moe_dynamic_max_plan_entries_per_wave")
            {
                config.moe_rebalance.dynamic_max_plan_entries_per_wave =
                    parseNonNegativeUint32Value(value, "moe_dynamic_max_plan_entries_per_wave");
            }
            else if (normalized_key == "moe_dynamic_min_window_activations")
            {
                config.moe_rebalance.dynamic_min_window_activations =
                    parseNonNegativeUint64Value(value, "moe_dynamic_min_window_activations");
            }
            else if (normalized_key == "moe_device_rebalance_maintenance_slack_tokens")
            {
                config.moe_rebalance.device_maintenance_slack_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe_device_rebalance_maintenance_slack_tokens");
            }
            else if (normalized_key == "moe_device_rebalance_min_maintenance_period_tokens")
            {
                config.moe_rebalance.device_min_maintenance_period_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe_device_rebalance_min_maintenance_period_tokens");
            }
            else if (normalized_key == "moe_device_rebalance_initial_maintenance_period_tokens")
            {
                config.moe_rebalance.device_initial_maintenance_period_tokens =
                    parseNonNegativeIntValue(
                        value,
                        "moe_device_rebalance_initial_maintenance_period_tokens");
            }
            else if (normalized_key == "moe_device_rebalance_min_load_spread_improvement")
            {
                config.moe_rebalance.device_min_load_spread_improvement =
                    parseNonNegativeUint32Value(value, "moe_device_rebalance_min_load_spread_improvement");
            }
            else if (normalized_key == "moe_device_rebalance_min_load_spread_improvement_divisor")
            {
                config.moe_rebalance.device_min_load_spread_improvement_divisor =
                    parseNonNegativeUint32Value(
                        value,
                        "moe_device_rebalance_min_load_spread_improvement_divisor");
            }
            else if (normalized_key == "moe_device_rebalance_min_wave_spread_improvement_per_payload_slot")
            {
                config.moe_rebalance.device_min_wave_spread_improvement_per_payload_slot =
                    parseNonNegativeUint32Value(
                        value,
                        "moe_device_rebalance_min_wave_spread_improvement_per_payload_slot");
            }
            else if (normalized_key ==
                     "moe_device_rebalance_min_foreign_rows_per_critical_path_payload_slot")
            {
                config.moe_rebalance
                    .device_min_foreign_rows_per_critical_path_payload_slot =
                    parseNonNegativeUint32Value(
                        value,
                        "moe_device_rebalance_min_foreign_rows_per_critical_path_payload_slot");
            }
            else if (normalized_key == "moe_device_rebalance_min_router_spread_improvement_per_payload_slot")
            {
                config.moe_rebalance.device_min_router_spread_improvement_per_payload_slot =
                    parseNonNegativeUint32Value(
                        value,
                        "moe_device_rebalance_min_router_spread_improvement_per_payload_slot");
            }
            else if (normalized_key == "moe_device_rebalance_max_post_wave_load_spread_permille")
            {
                config.moe_rebalance.device_max_post_wave_load_spread_per_mille =
                    parseNonNegativeUint32Value(
                        value,
                        "moe_device_rebalance_max_post_wave_load_spread_permille");
            }
            else if (normalized_key == "moe_routed_prefill_llep_alpha_numerator")
            {
                config.moe_routed_prefill.llep_alpha_numerator =
                    parsePositiveUint32Value(
                        value,
                        "moe_routed_prefill_llep_alpha_numerator");
            }
            else if (normalized_key == "moe_routed_prefill_llep_alpha_denominator")
            {
                config.moe_routed_prefill.llep_alpha_denominator =
                    parsePositiveUint32Value(
                        value,
                        "moe_routed_prefill_llep_alpha_denominator");
            }
            else if (normalized_key == "moe_routed_prefill_llep_lambda_numerator")
            {
                config.moe_routed_prefill.llep_lambda_numerator =
                    parsePositiveUint32Value(
                        value,
                        "moe_routed_prefill_llep_lambda_numerator");
            }
            else if (normalized_key == "moe_routed_prefill_llep_lambda_denominator")
            {
                config.moe_routed_prefill.llep_lambda_denominator =
                    parsePositiveUint32Value(
                        value,
                        "moe_routed_prefill_llep_lambda_denominator");
            }
            else if (normalized_key == "moe_routed_prefill_llep_enable_balanced_skip")
            {
                config.moe_routed_prefill.llep_enable_balanced_skip =
                    parseBoolValue(value);
            }
            else if (normalized_key == "moe_release_raw_expert_weights")
            {
                config.moe_rebalance.release_raw_expert_weights = parseBoolValue(value);
            }
            else if (key == "mpi_profile" || key == "mpi-profile")
            {
                auto profile = parseMPIProfile(value);
                if (profile)
                {
                    config.mpi_profile = *profile;
                }
            }
        }

        auto normalize_errors = normalizeMoERoutedExpertPlacementDomains(config);
        if (!normalize_errors.empty())
        {
            throw std::invalid_argument(formatMoERoutedExpertPlacementValidationErrors(normalize_errors));
        }
        settleMovementCapacity(config);

        config.ngram_table_policy.validate();
        publishOrchestrationStartupPolicy(config);
        return config;
    }

    // =========================================================================
    // Help text
    // =========================================================================

    std::string OrchestrationConfigParser::getHelpText()
    {
        // Help text is auto-generated from the structured CLI spec so flag
        // wiring and help text can never drift apart.
        static const CliSpec<OrchestrationConfig> spec = buildSpec();

        const std::string header =
            "\nLlaminar V2 LLM Inference Engine\n\n"
            "Usage: llaminar2 [OPTIONS]\n";

        const std::string footer =
            "Examples:\n"
            "  llaminar2 -m model.gguf -p \"Hello world\" -n 50\n"
            "  llaminar2 -m model.gguf --chat\n"
            "  llaminar2 -m model.gguf --benchmark -n 100\n"
            "  llaminar2 -m model.gguf --tp 2 --tp-devices \"cuda:0,cuda:1\"\n"
            "  llaminar2 -m model.gguf -d cuda:0 --fused-attention-backend jit\n";

        return spec.getHelpText(header, footer);
    }

    std::string OrchestrationConfigParser::getCommandHelpText(
        const CliSpec<OrchestrationConfig> &options, const std::string &header)
    {
        auto spec = buildSpec();
        spec.extend(options);
        return spec.getHelpText(header);
    }

} // namespace llaminar2
