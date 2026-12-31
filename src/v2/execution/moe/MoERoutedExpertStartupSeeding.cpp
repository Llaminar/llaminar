/**
 * @file MoERoutedExpertStartupSeeding.cpp
 * @brief Implementation of Track 72B live multi-domain startup seeding and prior I/O.
 */

#include "MoERoutedExpertStartupSeeding.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace llaminar2
{
    namespace
    {
        using Json = nlohmann::json;

        constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
        constexpr uint64_t kFnvPrime = 1099511628211ULL;

        inline void fnvMixBytes(uint64_t &hash, const void *data, size_t len) noexcept
        {
            const auto *bytes = static_cast<const uint8_t *>(data);
            for (size_t i = 0; i < len; ++i)
            {
                hash ^= static_cast<uint64_t>(bytes[i]);
                hash *= kFnvPrime;
            }
        }

        inline void fnvMixU64(uint64_t &hash, uint64_t value) noexcept
        {
            fnvMixBytes(hash, &value, sizeof(value));
        }

        inline void fnvMixDouble(uint64_t &hash, double value) noexcept
        {
            // Canonicalize -0.0 to +0.0 so fingerprints are representation-invariant.
            const double canonical = (value == 0.0) ? 0.0 : value;
            uint64_t bits = 0;
            std::memcpy(&bits, &canonical, sizeof(bits));
            fnvMixU64(hash, bits);
        }

        inline void fnvMixString(uint64_t &hash, std::string_view text) noexcept
        {
            fnvMixU64(hash, static_cast<uint64_t>(text.size()));
            if (!text.empty())
                fnvMixBytes(hash, text.data(), text.size());
        }

        void validatePriorStructure(const MoERoutedExpertRoutingPrior &prior)
        {
            if (prior.first_model_layer < 0 || prior.num_layers <= 0 ||
                prior.num_experts <= 0 ||
                prior.num_layers > std::numeric_limits<int>::max() - prior.first_model_layer)
            {
                throw std::invalid_argument(
                    "MoE routing prior requires valid positive layer/expert geometry");
            }
            if (prior.domains.empty())
            {
                throw std::invalid_argument(
                    "MoE routing prior requires at least one domain");
            }
            const size_t layers = static_cast<size_t>(prior.num_layers);
            const size_t experts = static_cast<size_t>(prior.num_experts);
            if (layers > std::numeric_limits<size_t>::max() / experts)
            {
                throw std::invalid_argument(
                    "MoE routing prior layer*expert geometry overflows");
            }
            const size_t expected_scores = layers * experts;
            std::unordered_set<std::string> seen_names;
            seen_names.reserve(prior.domains.size());
            for (const auto &domain : prior.domains)
            {
                if (domain.name.empty())
                {
                    throw std::invalid_argument(
                        "MoE routing prior domain name must be non-empty");
                }
                if (!seen_names.insert(domain.name).second)
                {
                    throw std::invalid_argument(
                        "MoE routing prior contains duplicate domain name '" +
                        domain.name + "'");
                }
                if (!std::isfinite(domain.weight) || domain.weight <= 0.0)
                {
                    throw std::invalid_argument(
                        "MoE routing prior domain '" + domain.name +
                        "' weight must be finite and positive");
                }
                if (domain.layer_expert_scores.size() != expected_scores)
                {
                    throw std::invalid_argument(
                        "MoE routing prior domain '" + domain.name +
                        "' score count does not match num_layers * num_experts");
                }
                for (const double score : domain.layer_expert_scores)
                {
                    if (!std::isfinite(score) || score < 0.0)
                    {
                        throw std::invalid_argument(
                            "MoE routing prior domain '" + domain.name +
                            "' contains negative or non-finite score");
                    }
                }
            }
        }

        /**
         * @brief Strip standard GGUF multi-shard suffix `-NNNNN-of-MMMMM` if present.
         * @return Base stem without shard suffix, or empty string if no suffix matched.
         */
        std::string stripGGUFShardSuffix(std::string_view stem)
        {
            // Match exact "-<digits>-of-<digits>" suffix.
            const size_t of_pos = stem.rfind("-of-");
            if (of_pos == std::string_view::npos || of_pos == 0)
                return {};
            const std::string_view total_str = stem.substr(of_pos + 4);
            if (total_str.empty() ||
                !std::all_of(total_str.begin(), total_str.end(),
                             [](unsigned char c) { return c >= '0' && c <= '9'; }))
            {
                return {};
            }
            const std::string_view before_of = stem.substr(0, of_pos);
            const size_t dash_pos = before_of.rfind('-');
            if (dash_pos == std::string_view::npos || dash_pos == 0)
                return {};
            const std::string_view shard_str = before_of.substr(dash_pos + 1);
            if (shard_str.empty() ||
                !std::all_of(shard_str.begin(), shard_str.end(),
                             [](unsigned char c) { return c >= '0' && c <= '9'; }))
            {
                return {};
            }
            return std::string(before_of.substr(0, dash_pos));
        }

        /** @brief Select the highest-priority (smallest numeric priority) routed tier. */
        size_t selectHotTierIndex(const MoERoutedExpertPlacementPlan &plan)
        {
            if (plan.routed_tiers.empty())
            {
                throw std::invalid_argument(
                    "MoE startup seeding requires at least one routed tier");
            }
            size_t best = 0;
            for (size_t i = 1; i < plan.routed_tiers.size(); ++i)
            {
                if (plan.routed_tiers[i].priority < plan.routed_tiers[best].priority)
                    best = i;
            }
            return best;
        }

        MoERoutedExpertStartupSeedingPolicy toPlannerPolicy(
            MoERoutedExpertStartupSeedingMode mode)
        {
            switch (mode)
            {
            case MoERoutedExpertStartupSeedingMode::BalancedDomainUnion:
                return MoERoutedExpertStartupSeedingPolicy::BalancedDomainUnion;
            case MoERoutedExpertStartupSeedingMode::PooledWeightedMixture:
                return MoERoutedExpertStartupSeedingPolicy::PooledWeightedMixture;
            case MoERoutedExpertStartupSeedingMode::Disabled:
                break;
            }
            throw std::invalid_argument(
                "Disabled startup seeding mode has no planner seeding policy");
        }

        const char *plannerPolicyName(MoERoutedExpertStartupSeedingPolicy policy) noexcept
        {
            switch (policy)
            {
            case MoERoutedExpertStartupSeedingPolicy::PooledWeightedMixture:
                return "pooled_weighted_mixture";
            case MoERoutedExpertStartupSeedingPolicy::BalancedDomainUnion:
                return "balanced_domain_union";
            }
            return "unknown";
        }
    } // namespace

    std::vector<std::string> validateMoERoutedExpertStartupSeedingConfig(
        const MoERoutedExpertStartupSeedingConfig &config,
        MoERebalanceRuntimeMode rebalance_mode)
    {
        std::vector<std::string> errors;
        if (config.mode != MoERoutedExpertStartupSeedingMode::BalancedDomainUnion &&
            config.mode != MoERoutedExpertStartupSeedingMode::PooledWeightedMixture &&
            config.mode != MoERoutedExpertStartupSeedingMode::Disabled)
        {
            errors.push_back("MoE startup seeding mode is invalid");
        }
        if (config.mode == MoERoutedExpertStartupSeedingMode::Disabled &&
            !config.prior_path.empty())
        {
            errors.push_back(
                "MoE startup seeding cannot combine --moe-startup-seeding off with an explicit --moe-routing-prior path");
        }
        if (!config.export_prior_path.empty())
        {
            if (config.export_domain_name.empty())
            {
                errors.push_back(
                    "--moe-routing-prior-export requires a non-empty --moe-routing-prior-domain label");
            }
            if (!std::isfinite(config.export_domain_weight) ||
                config.export_domain_weight <= 0.0)
            {
                errors.push_back(
                    "--moe-routing-prior-domain-weight must be finite and positive");
            }
            if (!std::isfinite(config.export_interval_seconds) ||
                config.export_interval_seconds < 0.0)
            {
                errors.push_back(
                    "--moe-routing-prior-export-interval-seconds must be finite and non-negative");
            }
            if (rebalance_mode == MoERebalanceRuntimeMode::Off)
            {
                errors.push_back(
                    "--moe-routing-prior-export requires --moe-residency-maintenance observe or dynamic to record routing counts");
            }
        }
        else if (!config.export_domain_name.empty())
        {
            errors.push_back(
                "--moe-routing-prior-domain requires --moe-routing-prior-export <path>");
        }
        else if (!std::isfinite(config.export_domain_weight) ||
                 config.export_domain_weight <= 0.0)
        {
            errors.push_back(
                "--moe-routing-prior-domain-weight must be finite and positive");
        }
        else if (!std::isfinite(config.export_interval_seconds) ||
                 config.export_interval_seconds < 0.0)
        {
            errors.push_back(
                "--moe-routing-prior-export-interval-seconds must be finite and non-negative");
        }
        else if (config.export_interval_seconds > 0.0)
        {
            errors.push_back(
                "--moe-routing-prior-export-interval-seconds requires --moe-routing-prior-export <path>");
        }
        return errors;
    }

    uint64_t computeMoERoutedExpertRoutingPriorFingerprint(
        const MoERoutedExpertRoutingPrior &prior)
    {
        validatePriorStructure(prior);
        uint64_t hash = kFnvOffsetBasis;
        fnvMixString(hash, kMoERoutedExpertRoutingPriorSchemaKind);
        fnvMixU64(hash, static_cast<uint64_t>(kMoERoutedExpertRoutingPriorSchemaVersion));
        fnvMixU64(hash, static_cast<uint64_t>(prior.first_model_layer));
        fnvMixU64(hash, static_cast<uint64_t>(prior.num_layers));
        fnvMixU64(hash, static_cast<uint64_t>(prior.num_experts));
        fnvMixU64(hash, static_cast<uint64_t>(prior.domains.size()));
        for (const auto &domain : prior.domains)
        {
            fnvMixString(hash, domain.name);
            fnvMixDouble(hash, domain.weight);
            for (const double score : domain.layer_expert_scores)
                fnvMixDouble(hash, score);
        }
        return hash;
    }

    std::string serializeMoERoutedExpertRoutingPrior(
        const MoERoutedExpertRoutingPrior &prior)
    {
        validatePriorStructure(prior);
        const size_t layers = static_cast<size_t>(prior.num_layers);
        const size_t experts = static_cast<size_t>(prior.num_experts);

        Json domains_json = Json::array();
        for (const auto &domain : prior.domains)
        {
            Json matrix = Json::array();
            for (size_t l = 0; l < layers; ++l)
            {
                Json row = Json::array();
                const size_t base = l * experts;
                for (size_t e = 0; e < experts; ++e)
                    row.push_back(domain.layer_expert_scores[base + e]);
                matrix.push_back(std::move(row));
            }
            domains_json.push_back(Json{
                {"name", domain.name},
                {"weight", domain.weight},
                {"layer_expert_scores", std::move(matrix)},
            });
        }

        Json root{
            {"kind", kMoERoutedExpertRoutingPriorSchemaKind},
            {"schema_version", kMoERoutedExpertRoutingPriorSchemaVersion},
            {"first_model_layer", prior.first_model_layer},
            {"num_layers", prior.num_layers},
            {"num_experts", prior.num_experts},
            {"domains", std::move(domains_json)},
        };
        return root.dump(2) + "\n";
    }

    MoERoutedExpertRoutingPrior deserializeMoERoutedExpertRoutingPrior(
        std::string_view document)
    {
        Json root;
        try
        {
            root = Json::parse(document.begin(), document.end());
        }
        catch (const std::exception &e)
        {
            throw std::invalid_argument(
                std::string("Failed to parse MoE routing prior JSON: ") + e.what());
        }
        if (!root.is_object())
        {
            throw std::invalid_argument(
                "MoE routing prior JSON root must be an object");
        }

        static const std::set<std::string> kAllowedRootKeys = {
            "kind", "schema_version", "first_model_layer",
            "num_layers", "num_experts", "domains"};
        for (const auto &[key, _] : root.items())
        {
            if (!kAllowedRootKeys.contains(key))
            {
                throw std::invalid_argument(
                    "MoE routing prior JSON contains unknown top-level field '" +
                    key + "'");
            }
        }
        for (const auto &required : kAllowedRootKeys)
        {
            if (!root.contains(required))
            {
                throw std::invalid_argument(
                    "MoE routing prior JSON missing required field '" +
                    required + "'");
            }
        }

        if (!root.at("kind").is_string() ||
            root.at("kind").get<std::string>() != kMoERoutedExpertRoutingPriorSchemaKind)
        {
            throw std::invalid_argument(
                "MoE routing prior JSON kind must be '" +
                std::string(kMoERoutedExpertRoutingPriorSchemaKind) + "'");
        }
        if (!root.at("schema_version").is_number_integer() ||
            root.at("schema_version").get<int64_t>() !=
                kMoERoutedExpertRoutingPriorSchemaVersion)
        {
            throw std::invalid_argument(
                "MoE routing prior JSON requires schema_version " +
                std::to_string(kMoERoutedExpertRoutingPriorSchemaVersion));
        }

        auto parseIntField = [&root](const char *key) -> int
        {
            const auto &field = root.at(key);
            if (!field.is_number_integer())
            {
                throw std::invalid_argument(
                    std::string("MoE routing prior field '") + key +
                    "' must be an integer");
            }
            const int64_t val = field.get<int64_t>();
            if (val < std::numeric_limits<int>::min() ||
                val > std::numeric_limits<int>::max())
            {
                throw std::invalid_argument(
                    std::string("MoE routing prior field '") + key +
                    "' is out of int range");
            }
            return static_cast<int>(val);
        };

        MoERoutedExpertRoutingPrior prior;
        prior.first_model_layer = parseIntField("first_model_layer");
        prior.num_layers = parseIntField("num_layers");
        prior.num_experts = parseIntField("num_experts");
        if (prior.first_model_layer < 0 || prior.num_layers <= 0 ||
            prior.num_experts <= 0 ||
            prior.num_layers > std::numeric_limits<int>::max() - prior.first_model_layer)
        {
            throw std::invalid_argument(
                "MoE routing prior JSON has invalid layer/expert geometry");
        }

        const auto &domains_json = root.at("domains");
        if (!domains_json.is_array() || domains_json.empty())
        {
            throw std::invalid_argument(
                "MoE routing prior JSON 'domains' must be a non-empty array");
        }

        static const std::set<std::string> kAllowedDomainKeys = {
            "name", "weight", "layer_expert_scores"};
        const size_t layers = static_cast<size_t>(prior.num_layers);
        const size_t experts = static_cast<size_t>(prior.num_experts);
        if (layers > std::numeric_limits<size_t>::max() / experts)
        {
            throw std::invalid_argument(
                "MoE routing prior layer*expert geometry overflows");
        }

        prior.domains.reserve(domains_json.size());
        for (size_t d = 0; d < domains_json.size(); ++d)
        {
            const auto &dom = domains_json[d];
            if (!dom.is_object())
            {
                throw std::invalid_argument(
                    "MoE routing prior domain[" + std::to_string(d) +
                    "] must be an object");
            }
            for (const auto &[key, _] : dom.items())
            {
                if (!kAllowedDomainKeys.contains(key))
                {
                    throw std::invalid_argument(
                        "MoE routing prior domain[" + std::to_string(d) +
                        "] contains unknown field '" + key + "'");
                }
            }
            for (const auto &required : kAllowedDomainKeys)
            {
                if (!dom.contains(required))
                {
                    throw std::invalid_argument(
                        "MoE routing prior domain[" + std::to_string(d) +
                        "] missing required field '" + required + "'");
                }
            }
            if (!dom.at("name").is_string())
            {
                throw std::invalid_argument(
                    "MoE routing prior domain[" + std::to_string(d) +
                    "].name must be a string");
            }
            if (!dom.at("weight").is_number())
            {
                throw std::invalid_argument(
                    "MoE routing prior domain[" + std::to_string(d) +
                    "].weight must be a number");
            }
            const auto &matrix = dom.at("layer_expert_scores");
            if (!matrix.is_array() || matrix.size() != layers)
            {
                throw std::invalid_argument(
                    "MoE routing prior domain[" + std::to_string(d) +
                    "].layer_expert_scores must have exactly num_layers rows");
            }

            MoERoutedExpertDomainSeedEvidence evidence;
            evidence.name = dom.at("name").get<std::string>();
            evidence.weight = dom.at("weight").get<double>();
            evidence.layer_expert_scores.resize(layers * experts, 0.0);

            for (size_t l = 0; l < layers; ++l)
            {
                const auto &row = matrix[l];
                if (!row.is_array() || row.size() != experts)
                {
                    throw std::invalid_argument(
                        "MoE routing prior domain '" + evidence.name +
                        "' layer " + std::to_string(prior.first_model_layer + static_cast<int>(l)) +
                        " must contain exactly num_experts entries");
                }
                const size_t base = l * experts;
                for (size_t e = 0; e < experts; ++e)
                {
                    if (!row[e].is_number())
                    {
                        throw std::invalid_argument(
                            "MoE routing prior domain '" + evidence.name +
                            "' contains non-numeric score");
                    }
                    const double val = row[e].get<double>();
                    if (!std::isfinite(val) || val < 0.0)
                    {
                        throw std::invalid_argument(
                            "MoE routing prior domain '" + evidence.name +
                            "' contains negative or non-finite score");
                    }
                    evidence.layer_expert_scores[base + e] = val;
                }
            }
            prior.domains.push_back(std::move(evidence));
        }

        prior.content_fingerprint = computeMoERoutedExpertRoutingPriorFingerprint(prior);
        return prior;
    }

    MoERoutedExpertRoutingPrior loadMoERoutedExpertRoutingPrior(
        const std::string &path)
    {
        if (path.empty())
        {
            throw std::invalid_argument(
                "MoE routing prior path must be non-empty");
        }
        std::ifstream file(path, std::ios::in | std::ios::binary);
        if (!file)
        {
            throw std::runtime_error(
                "Failed to open MoE routing prior file '" + path + "'");
        }
        std::ostringstream buffer;
        buffer << file.rdbuf();
        if (!file.good() && !file.eof())
        {
            throw std::runtime_error(
                "Failed to read MoE routing prior file '" + path + "'");
        }
        return deserializeMoERoutedExpertRoutingPrior(buffer.str());
    }

    void upsertMoERoutedExpertRoutingPriorDomain(
        const std::string &path,
        int first_model_layer,
        int num_layers,
        int num_experts,
        const MoERoutedExpertDomainSeedEvidence &domain)
    {
        if (path.empty())
        {
            throw std::invalid_argument(
                "MoE routing prior export path must be non-empty");
        }
        MoERoutedExpertRoutingPrior prior;
        std::error_code ec;
        if (std::filesystem::exists(path, ec) && !ec)
        {
            prior = loadMoERoutedExpertRoutingPrior(path);
            if (prior.first_model_layer != first_model_layer ||
                prior.num_layers != num_layers ||
                prior.num_experts != num_experts)
            {
                throw std::invalid_argument(
                    "Existing MoE routing prior '" + path +
                    "' has incompatible geometry (existing layers=" +
                    std::to_string(prior.num_layers) + " first=" +
                    std::to_string(prior.first_model_layer) + " experts=" +
                    std::to_string(prior.num_experts) + ", requested layers=" +
                    std::to_string(num_layers) + " first=" +
                    std::to_string(first_model_layer) + " experts=" +
                    std::to_string(num_experts) + ")");
            }
            auto it = std::find_if(
                prior.domains.begin(), prior.domains.end(),
                [&](const MoERoutedExpertDomainSeedEvidence &existing)
                { return existing.name == domain.name; });
            if (it != prior.domains.end())
                *it = domain;
            else
                prior.domains.push_back(domain);
        }
        else
        {
            prior.first_model_layer = first_model_layer;
            prior.num_layers = num_layers;
            prior.num_experts = num_experts;
            prior.domains.push_back(domain);
        }

        const std::string payload = serializeMoERoutedExpertRoutingPrior(prior);
        const std::filesystem::path target(path);
        if (target.has_parent_path() && !target.parent_path().empty())
            std::filesystem::create_directories(target.parent_path());

        const std::filesystem::path tmp_path =
            target.string() + ".tmp." + std::to_string(prior.domains.size());
        {
            std::ofstream out(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
            if (!out)
            {
                throw std::runtime_error(
                    "Failed to open temporary MoE routing prior export file '" +
                    tmp_path.string() + "'");
            }
            out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            out.flush();
            if (!out)
            {
                std::error_code rm_ec;
                std::filesystem::remove(tmp_path, rm_ec);
                throw std::runtime_error(
                    "Failed to write MoE routing prior export file '" +
                    tmp_path.string() + "'");
            }
        }
        std::filesystem::rename(tmp_path, target);
    }

    std::optional<ResolvedMoERoutedExpertRoutingPriorPath>
    resolveMoERoutedExpertRoutingPriorPath(
        std::string_view model_path,
        const std::optional<MoERoutedExpertStartupSeedingConfig> &config)
    {
        if (config)
        {
            if (config->mode == MoERoutedExpertStartupSeedingMode::Disabled)
                return std::nullopt;
            if (!config->prior_path.empty())
            {
                return ResolvedMoERoutedExpertRoutingPriorPath{
                    .path = config->prior_path,
                    .source = MoERoutedExpertStartupSeedingSource::ExplicitPath,
                };
            }
        }

        if (model_path.empty())
            return std::nullopt;

        const std::filesystem::path model_fs(model_path);
        const std::filesystem::path dir = model_fs.parent_path();
        if (dir.empty())
            return std::nullopt;

        const std::string stem = model_fs.stem().string();
        std::vector<std::filesystem::path> candidates;
        if (!stem.empty())
        {
            candidates.push_back(dir / (stem + ".moe-routing-prior.json"));
            const std::string sharded_base = stripGGUFShardSuffix(stem);
            if (!sharded_base.empty() && sharded_base != stem)
                candidates.push_back(dir / (sharded_base + ".moe-routing-prior.json"));
        }
        candidates.push_back(dir / "moe-routing-prior.json");

        std::error_code ec;
        for (const auto &candidate : candidates)
        {
            if (std::filesystem::is_regular_file(candidate, ec) && !ec)
            {
                return ResolvedMoERoutedExpertRoutingPriorPath{
                    .path = candidate.string(),
                    .source = MoERoutedExpertStartupSeedingSource::ModelSidecar,
                };
            }
            ec.clear();
        }
        return std::nullopt;
    }

    MoERoutedExpertStartupSeedingSummary applyMoERoutedExpertStartupSeeding(
        MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertModelMetadata &metadata,
        std::string_view model_path,
        const std::optional<MoERoutedExpertStartupSeedingConfig> &config)
    {
        MoERoutedExpertStartupSeedingSummary summary;
        if (!plan.enabled || !plan.placements.empty() ||
            !plan.initial_layer_order_overrides.empty())
        {
            return summary;
        }
        if (plan.residency_policy == RoutedExpertResidencyPolicy::ExplicitMasks ||
            plan.residency_policy == RoutedExpertResidencyPolicy::Disabled)
        {
            return summary;
        }
        if (plan.routed_tiers.size() < 2u)
        {
            return summary;
        }
        if (config)
        {
            const auto cfg_errors = validateMoERoutedExpertStartupSeedingConfig(
                *config, MoERebalanceRuntimeMode::Dynamic);
            if (!cfg_errors.empty())
                throw std::invalid_argument(cfg_errors.front());
        }

        const auto resolved = resolveMoERoutedExpertRoutingPriorPath(model_path, config);
        if (!resolved)
            return summary;

        const MoERoutedExpertRoutingPrior prior =
            loadMoERoutedExpertRoutingPrior(resolved->path);
        if (prior.num_experts != metadata.num_experts)
        {
            throw std::invalid_argument(
                "MoE routing prior '" + resolved->path + "' expert count (" +
                std::to_string(prior.num_experts) +
                ") does not match model expert count (" +
                std::to_string(metadata.num_experts) + ")");
        }

        const int meta_begin = metadata.first_model_layer;
        const int meta_end = metadata.first_model_layer + metadata.num_layers;
        const int prior_begin = prior.first_model_layer;
        const int prior_end = prior.first_model_layer + prior.num_layers;
        const int overlap_begin = std::max(meta_begin, prior_begin);
        const int overlap_end = std::min(meta_end, prior_end);
        if (overlap_begin >= overlap_end)
        {
            throw std::invalid_argument(
                "MoE routing prior '" + resolved->path + "' layer interval [" +
                std::to_string(prior_begin) + ", " + std::to_string(prior_end) +
                ") does not overlap model stage interval [" +
                std::to_string(meta_begin) + ", " + std::to_string(meta_end) + ")");
        }

        const int overlap_layers = overlap_end - overlap_begin;
        const size_t experts = static_cast<size_t>(metadata.num_experts);
        const MoERoutedExpertStartupSeedingMode mode =
            config ? config->mode
                   : MoERoutedExpertStartupSeedingMode::BalancedDomainUnion;
        const MoERoutedExpertStartupSeedingPolicy policy = toPlannerPolicy(mode);

        // Slice each domain's scores onto the exact contiguous overlap interval.
        std::vector<MoERoutedExpertDomainSeedEvidence> sliced_domains;
        sliced_domains.reserve(prior.domains.size());
        const size_t src_row_offset =
            static_cast<size_t>(overlap_begin - prior_begin);
        for (const auto &dom : prior.domains)
        {
            MoERoutedExpertDomainSeedEvidence sliced;
            sliced.name = dom.name;
            sliced.weight = dom.weight;
            sliced.layer_expert_scores.assign(
                dom.layer_expert_scores.begin() +
                    static_cast<std::ptrdiff_t>(src_row_offset * experts),
                dom.layer_expert_scores.begin() +
                    static_cast<std::ptrdiff_t>(
                        (src_row_offset + static_cast<size_t>(overlap_layers)) * experts));
            sliced_domains.push_back(std::move(sliced));
        }

        // Extract exact hot-tier per-layer capacity C_l from the highest-priority tier.
        const size_t hot_tier_idx = selectHotTierIndex(plan);
        const auto &hot_tier = plan.routed_tiers[hot_tier_idx];
        std::vector<int> hot_capacities(static_cast<size_t>(overlap_layers), 0);
        double hot_cap_sum = 0.0;
        for (int offset = 0; offset < overlap_layers; ++offset)
        {
            const int model_layer = overlap_begin + offset;
            const size_t plan_row =
                static_cast<size_t>(model_layer - plan.first_model_layer);
            int cap = 0;
            if (!hot_tier.resolved_live_experts_per_layer.empty())
            {
                if (plan_row >= hot_tier.resolved_live_experts_per_layer.size())
                {
                    throw std::invalid_argument(
                        "MoE startup seeding hot tier resolved_live_experts_per_layer does not cover model layer " +
                        std::to_string(model_layer));
                }
                cap = hot_tier.resolved_live_experts_per_layer[plan_row];
            }
            else if (hot_tier.max_experts_per_layer > 0)
            {
                cap = std::min(hot_tier.max_experts_per_layer, metadata.num_experts);
            }
            else if (policy == MoERoutedExpertStartupSeedingPolicy::BalancedDomainUnion)
            {
                throw std::invalid_argument(
                    "BalancedDomainUnion startup seeding requires resolved per-layer or explicit hot-tier capacity on tier '" +
                    hot_tier.name + "'");
            }
            if (cap < 0 || cap > metadata.num_experts)
            {
                throw std::invalid_argument(
                    "MoE startup seeding hot-tier capacity out of range at layer " +
                    std::to_string(model_layer));
            }
            hot_capacities[static_cast<size_t>(offset)] = cap;
            hot_cap_sum += static_cast<double>(cap);
        }

        MoERoutedExpertStartupSeedingOptions planner_options{
            .policy = policy,
            .first_model_layer = overlap_begin,
            .num_layers = overlap_layers,
            .num_experts = metadata.num_experts,
            .hot_tier_capacity_per_layer = hot_capacities,
        };
        auto overrides =
            MoERoutedExpertPlacementPlanner::buildMultiDomainStartupLayerOrderOverrides(
                sliced_domains, planner_options);

        // Compute deterministic expected hit-rate & minimax diagnostics over the prior.
        double weight_sum = 0.0;
        for (const auto &dom : sliced_domains)
            weight_sum += dom.weight;
        std::vector<double> norm_weights(sliced_domains.size(), 0.0);
        for (size_t d = 0; d < sliced_domains.size(); ++d)
            norm_weights[d] = sliced_domains[d].weight / weight_sum;

        std::vector<int> ordinal_order(experts);
        std::iota(ordinal_order.begin(), ordinal_order.end(), 0);

        std::vector<double> domain_seeded_sum(sliced_domains.size(), 0.0);
        std::vector<double> domain_base_sum(sliced_domains.size(), 0.0);
        double pooled_seeded_sum = 0.0;
        double pooled_base_sum = 0.0;
        double min_oracle_ratio = 1.0;
        size_t partial_layers = 0;

        std::vector<int> scratch_oracle(experts);
        for (size_t l = 0; l < static_cast<size_t>(overlap_layers); ++l)
        {
            const int cap = hot_capacities[l];
            const size_t row_base = l * experts;
            if (cap > 0 && cap < metadata.num_experts)
                ++partial_layers;
            for (size_t d = 0; d < sliced_domains.size(); ++d)
            {
                const std::span<const double> row_scores(
                    sliced_domains[d].layer_expert_scores.data() + row_base,
                    experts);
                const double h_seed =
                    MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                        row_scores, overrides[l].expert_ids, cap);
                const double h_base =
                    MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                        row_scores, ordinal_order, cap);
                domain_seeded_sum[d] += h_seed;
                domain_base_sum[d] += h_base;
                pooled_seeded_sum += norm_weights[d] * h_seed;
                pooled_base_sum += norm_weights[d] * h_base;

                if (cap > 0 && cap < metadata.num_experts)
                {
                    std::iota(scratch_oracle.begin(), scratch_oracle.end(), 0);
                    std::sort(
                        scratch_oracle.begin(), scratch_oracle.end(),
                        [&row_scores](int lhs, int rhs) noexcept
                        {
                            const double ls = row_scores[static_cast<size_t>(lhs)];
                            const double rs = row_scores[static_cast<size_t>(rhs)];
                            return ls != rs ? ls > rs : lhs < rhs;
                        });
                    const double h_opt =
                        MoERoutedExpertPlacementPlanner::expectedLayerHitRate(
                            row_scores, scratch_oracle, cap);
                    if (h_opt > 0.0)
                        min_oracle_ratio = std::min(min_oracle_ratio, h_seed / h_opt);
                }
            }
        }

        const double inv_layers = 1.0 / static_cast<double>(overlap_layers);
        double min_dom_seeded = 1.0;
        double min_dom_base = 1.0;
        for (size_t d = 0; d < sliced_domains.size(); ++d)
        {
            min_dom_seeded = std::min(min_dom_seeded, domain_seeded_sum[d] * inv_layers);
            min_dom_base = std::min(min_dom_base, domain_base_sum[d] * inv_layers);
        }

        plan.initial_layer_order_overrides = std::move(overrides);

        summary.applied = true;
        summary.source = resolved->source;
        summary.policy = policy;
        summary.resolved_prior_path = resolved->path;
        summary.content_fingerprint = prior.content_fingerprint;
        summary.domain_count = sliced_domains.size();
        summary.seeded_layers = static_cast<size_t>(overlap_layers);
        summary.avg_hot_capacity = hot_cap_sum * inv_layers;
        summary.avg_expected_pooled_hit_rate = pooled_seeded_sum * inv_layers;
        summary.avg_expected_baseline_hit_rate = pooled_base_sum * inv_layers;
        summary.min_domain_expected_hit_rate = min_dom_seeded;
        summary.min_domain_baseline_hit_rate = min_dom_base;
        summary.min_domain_oracle_ratio = partial_layers > 0 ? min_oracle_ratio : 1.0;

        std::ostringstream fp_hex;
        fp_hex << std::hex << std::setfill('0') << std::setw(16)
               << summary.content_fingerprint;

        LOG_INFO("[MoEStartupSeeding] Applied Track 72B multi-domain startup seeding"
                 << " policy=" << plannerPolicyName(summary.policy)
                 << " source=" << moeRoutedExpertStartupSeedingSourceToString(summary.source)
                 << " prior=" << summary.resolved_prior_path
                 << " fp=0x" << fp_hex.str()
                 << " domains=" << summary.domain_count
                 << " seeded_layers=" << summary.seeded_layers << "/" << metadata.num_layers
                 << " avg_tier0_cap=" << std::fixed << std::setprecision(1) << summary.avg_hot_capacity
                 << " prior_pooled_hit=" << std::setprecision(2)
                 << (summary.avg_expected_pooled_hit_rate * 100.0) << "% (base="
                 << (summary.avg_expected_baseline_hit_rate * 100.0) << "%, +"
                 << ((summary.avg_expected_pooled_hit_rate - summary.avg_expected_baseline_hit_rate) * 100.0)
                 << "pp)"
                 << " min_domain_hit=" << (summary.min_domain_expected_hit_rate * 100.0)
                 << "% (min_oracle_ratio=" << std::setprecision(3) << summary.min_domain_oracle_ratio << ")");

        PerfStatsCollector::addCounter(
            "moe_overlay_residency",
            "startup_seeding_applied",
            1.0,
            "model_setup",
            "expert_overlay",
            {{"policy", plannerPolicyName(summary.policy)},
             {"source", moeRoutedExpertStartupSeedingSourceToString(summary.source)},
             {"domains", std::to_string(summary.domain_count)},
             {"seeded_layers", std::to_string(summary.seeded_layers)},
             {"fingerprint", fp_hex.str()}});

        return summary;
    }

    MoEObservedTierZeroHitSummary computeObservedTierZeroHitRate(
        const DecodeExpertHistogram &histogram,
        const MoERoutedExpertPlacementPlan &plan,
        int main_inference_layer_count)
    {
        MoEObservedTierZeroHitSummary summary;
        if (!plan.enabled || plan.routed_tiers.empty() || plan.placements.empty())
            return summary;

        const int hot_tier_idx = static_cast<int>(selectHotTierIndex(plan));
        const int first_layer = histogram.firstModelLayer();
        const int end_layer = first_layer + histogram.config().num_layers;
        const int limit_layer =
            (main_inference_layer_count > first_layer &&
             main_inference_layer_count <= end_layer)
                ? main_inference_layer_count
                : end_layer;
        const int num_experts = histogram.config().num_experts;

        for (const auto &placement : plan.placements)
        {
            if (placement.layer < first_layer || placement.layer >= limit_layer)
                continue;
            const auto counts = histogram.layerHistogram(placement.layer);
            if (static_cast<int>(counts.size()) != num_experts ||
                static_cast<int>(placement.routed_expert_tier.size()) != num_experts)
                continue;
            uint64_t layer_total = 0;
            uint64_t layer_hot = 0;
            for (int e = 0; e < num_experts; ++e)
            {
                const uint64_t c = counts[static_cast<size_t>(e)];
                layer_total += c;
                if (placement.routed_expert_tier[static_cast<size_t>(e)] == hot_tier_idx)
                    layer_hot += c;
            }
            if (layer_total > 0)
            {
                ++summary.layers_with_counts;
                summary.total_activations += layer_total;
                summary.tier_zero_activations += layer_hot;
            }
        }

        if (summary.total_activations > 0)
        {
            summary.hit_rate =
                static_cast<double>(summary.tier_zero_activations) /
                static_cast<double>(summary.total_activations);
        }
        return summary;
    }

    MoEObservedTierZeroHitSummary exportMoERoutedExpertRoutingPriorFromHistogram(
        const DecodeExpertHistogram &histogram,
        const MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertStartupSeedingConfig &config,
        int main_inference_layer_count)
    {
        if (config.export_prior_path.empty() || config.export_domain_name.empty())
        {
            throw std::invalid_argument(
                "MoE routing prior export requires both export_prior_path and export_domain_name");
        }
        if (!std::isfinite(config.export_domain_weight) ||
            config.export_domain_weight <= 0.0)
        {
            throw std::invalid_argument(
                "MoE routing prior export weight must be finite and positive");
        }

        const int first_layer = histogram.firstModelLayer();
        const int total_layers = histogram.config().num_layers;
        const int num_experts = histogram.config().num_experts;
        const int end_layer =
            (main_inference_layer_count > first_layer &&
             main_inference_layer_count <= first_layer + total_layers)
                ? main_inference_layer_count
                : (first_layer + total_layers);
        const int export_layers = end_layer - first_layer;
        if (export_layers <= 0 || num_experts <= 0)
        {
            throw std::invalid_argument(
                "MoE routing prior export has invalid histogram layer/expert geometry");
        }

        MoERoutedExpertDomainSeedEvidence evidence;
        evidence.name = config.export_domain_name;
        evidence.weight = config.export_domain_weight;
        evidence.layer_expert_scores.resize(
            static_cast<size_t>(export_layers) * static_cast<size_t>(num_experts),
            0.0);

        uint64_t total_activations = 0;
        for (int offset = 0; offset < export_layers; ++offset)
        {
            const int layer = first_layer + offset;
            const auto counts = histogram.layerHistogram(layer);
            if (static_cast<int>(counts.size()) != num_experts)
            {
                throw std::logic_error(
                    "MoE routing prior export layer histogram width mismatch at layer " +
                    std::to_string(layer));
            }
            const size_t row_base =
                static_cast<size_t>(offset) * static_cast<size_t>(num_experts);
            for (int e = 0; e < num_experts; ++e)
            {
                const uint64_t c = counts[static_cast<size_t>(e)];
                total_activations += c;
                evidence.layer_expert_scores[row_base + static_cast<size_t>(e)] =
                    static_cast<double>(c);
            }
        }
        if (total_activations == 0)
        {
            throw std::runtime_error(
                "MoE routing prior export observed zero routed activations in host histogram; "
                "ensure --moe-residency-maintenance observe runs on a host-observed topology (e.g. GPU+CPU)");
        }

        upsertMoERoutedExpertRoutingPriorDomain(
            config.export_prior_path,
            first_layer,
            export_layers,
            num_experts,
            evidence);

        const auto hit_summary = computeObservedTierZeroHitRate(
            histogram, plan, main_inference_layer_count);

        LOG_INFO("[MoEStartupSeeding] Exported routing prior domain='"
                 << config.export_domain_name
                 << "' weight=" << config.export_domain_weight
                 << " layers=[" << first_layer << "," << end_layer << ")"
                 << " experts=" << num_experts
                 << " total_activations=" << total_activations
                 << " observed_tier0_hit=" << std::fixed << std::setprecision(2)
                 << (hit_summary.hit_rate * 100.0) << "% ("
                 << hit_summary.tier_zero_activations << "/"
                 << hit_summary.total_activations << ")"
                 << " -> " << config.export_prior_path);

        return hit_summary;
    }

} // namespace llaminar2
