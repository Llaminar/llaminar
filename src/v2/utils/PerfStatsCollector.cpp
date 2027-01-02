/**
 * @file PerfStatsCollector.cpp
 * @brief Immutable-policy structured performance evidence collection.
 *
 * Collection policy and record storage have deliberately separate lifetimes.
 * A policy reload parses the process environment once and release-publishes an
 * immutable snapshot. Hot counter/timer sites acquire-load that pointer and
 * return immediately when collection is disabled. Older snapshots are retained
 * until process exit, which gives concurrent readers RCU-like safety without a
 * reference-count increment, lock, environment lookup, or allocation in the
 * inference path.
 *
 * Only admitted record families enter the mutex-protected retained map; an export
 * filter must not hide accumulating sibling diagnostics. Callers constructing
 * expensive arguments or tags should additionally use the same immutable
 * @ref PerfStatsCollector::isRecordFamilyEnabled gate before construction.
 */

#include "PerfStatsCollector.h"

#include "DebugEnv.h"
#include "LlaminarPaths.h"
#include "Logger.h"
#include "ProfilingContext.h"
#include "fort.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <chrono>

namespace llaminar2
{
    namespace
    {
        struct PerfStatKey
        {
            PerfStatRecord::Kind kind = PerfStatRecord::Kind::Counter;
            std::string domain;
            std::string name;
            std::string phase;
            std::string device;
            PerfStatsCollector::Tags tags;

            bool operator<(const PerfStatKey &other) const
            {
                return std::tie(kind, domain, name, phase, device, tags) <
                       std::tie(other.kind, other.domain, other.name, other.phase, other.device, other.tags);
            }
        };

        struct PerfStatAccumulator
        {
            PerfStatRecord::Kind kind = PerfStatRecord::Kind::Counter;
            uint64_t count = 0;
            double value = 0.0;
            uint64_t total_ns = 0;
            uint64_t min_ns = std::numeric_limits<uint64_t>::max();
            uint64_t max_ns = 0;
            uint64_t sequence_word_count = 0;
            uint64_t sequence_digest_lo = 0;
            uint64_t sequence_digest_hi = 0;
            std::vector<uint64_t> sequence_minimum_words;
            std::vector<uint64_t> sequence_maximum_words;
        };

        struct PerfStatsState
        {
            std::mutex mutex;
            std::map<PerfStatKey, PerfStatAccumulator> records;
            size_t version = 0;
            size_t json_version = 0;
            size_t csv_version = 0;
            size_t summary_version = 0;
        };

        PerfStatsState &state()
        {
            static PerfStatsState instance;
            return instance;
        }

        /**
         * @brief One immutable, fully parsed PerfStats collection policy.
         *
         * The special CPU/GPU timing booleans retain the existing rule that an
         * explicit family switch overrides a narrower export filter. All other
         * domains are selected by @ref filters, or collectively by
         * @ref collect_all_domains.
         */
        struct PerfStatsCollectionPolicy
        {
            bool enabled = false;
            bool collect_all_domains = false;
            bool cpu_stage_timing = false;
            bool gpu_stage_timing = false;
            bool collect_cpu_stage_family = false;
            bool collect_gpu_stage_family = false;
            std::vector<std::string> filters;

            /** @return Whether the immutable filter selects @p domain. */
            [[nodiscard]] bool requestsDomain(
                std::string_view domain) const noexcept
            {
                if (!enabled || domain.empty())
                    return false;
                if (collect_all_domains)
                    return true;
                if ((domain == "stage_cpu" ||
                     domain == "stage_cpu_detail") &&
                    collect_cpu_stage_family)
                {
                    return true;
                }
                if ((domain == "stage_gpu" ||
                     domain == "mtp_stage_gpu") &&
                    collect_gpu_stage_family)
                {
                    return true;
                }
                return std::any_of(
                    filters.begin(),
                    filters.end(),
                    [domain](const std::string &filter)
                    {
                        return filter == "*" || filter == "all" ||
                               filter == domain ||
                               (filter.size() > domain.size() &&
                                filter.starts_with(domain) &&
                                filter[domain.size()] == '.');
                    });
            }
        };

        /**
         * @brief RCU-style owner for every published policy generation.
         *
         * Reloads are rare setup/test transitions. Retaining old generations
         * avoids a shared-pointer reference-count operation at every dormant
         * counter while making a concurrent reload safe for an existing reader.
         */
        struct PerfStatsPolicyAuthority
        {
            std::mutex publication_mutex;
            std::vector<std::unique_ptr<const PerfStatsCollectionPolicy>>
                generations;
            std::atomic<const PerfStatsCollectionPolicy *> published{nullptr};
        };

        PerfStatsPolicyAuthority &policyAuthority()
        {
            static PerfStatsPolicyAuthority authority;
            return authority;
        }

        std::string trim(std::string value)
        {
            value.erase(value.begin(), std::find_if(value.begin(), value.end(), [](unsigned char ch)
                                                    { return !std::isspace(ch); }));
            value.erase(std::find_if(value.rbegin(), value.rend(), [](unsigned char ch)
                                     { return !std::isspace(ch); })
                            .base(),
                        value.end());
            return value;
        }

        std::string normalizedEnvValue(const char *value)
        {
            if (!value)
                return {};
            std::string normalized = trim(value);
            std::transform(normalized.begin(), normalized.end(), normalized.begin(), [](unsigned char ch)
                           { return static_cast<char>(std::tolower(ch)); });
            return normalized;
        }

        bool isTruthyEnvValue(const char *value)
        {
            const std::string normalized = normalizedEnvValue(value);
            if (!normalized.empty() &&
                std::all_of(normalized.begin(), normalized.end(), [](unsigned char ch)
                            { return std::isdigit(ch) != 0; }))
            {
                return std::atoi(normalized.c_str()) != 0;
            }
            return normalized == "1" || normalized == "true" ||
                   normalized == "on" || normalized == "yes";
        }

        bool isFalseyEnvValue(const char *value)
        {
            const std::string normalized = normalizedEnvValue(value);
            return normalized.empty() || normalized == "0" || normalized == "false" ||
                   normalized == "off" || normalized == "no";
        }

        /**
         * @brief Return whether the deprecated unified profiling alias is enabled.
         *
         * The legacy switch is read directly from the process environment so it
         * cannot leak back into `DebugEnv::ProfileConfig` or
         * `DebugEnv::ExecutionConfig`.  This separation is architectural: a
         * request for measurements must never select eager execution, disable a
         * captured graph, or otherwise change the engine being measured.
         */
        bool legacyUnifiedProfilingRequested()
        {
            return isTruthyEnvValue(DebugEnv::envValue("LLAMINAR_PROFILING"));
        }

        bool isSummaryRequested()
        {
            return legacyUnifiedProfilingRequested() ||
                   !isFalseyEnvValue(DebugEnv::envValue("LLAMINAR_PERF_STATS_TABLE")) ||
                   !isFalseyEnvValue(DebugEnv::envValue("LLAMINAR_PERF_STATS_SUMMARY"));
        }

        size_t summaryLimitFromEnv()
        {
            const char *env = DebugEnv::envValue("LLAMINAR_PERF_STATS_TABLE_LIMIT");
            if (!env)
                return 120;
            const std::string normalized = normalizedEnvValue(env);
            if (normalized.empty() ||
                !std::all_of(normalized.begin(), normalized.end(), [](unsigned char ch)
                             { return std::isdigit(ch) != 0; }))
            {
                return 120;
            }
            const size_t parsed = static_cast<size_t>(std::strtoull(normalized.c_str(), nullptr, 10));
            return parsed == 0 ? 120 : parsed;
        }

        std::string exportPathFromEnv(const char *env_name, const char *default_path)
        {
            const char *value = DebugEnv::envValue(env_name);
            if (!value || isFalseyEnvValue(value))
                return {};
            if (isTruthyEnvValue(value))
                return default_path;
            return value;
        }

        /**
         * @brief Expand the explicit MPI-rank token in a diagnostic path.
         *
         * A rank-qualified path is an opt-in to per-participant evidence. Plain
         * paths retain the ordinary rank-zero-only behavior, preventing two MPI
         * processes from racing to replace the same report.
         */
        std::string expandRankToken(std::string path, int rank)
        {
            constexpr std::string_view token = "{rank}";
            const std::string replacement = std::to_string(std::max(rank, 0));
            size_t position = 0;
            while ((position = path.find(token, position)) != std::string::npos)
            {
                path.replace(position, token.size(), replacement);
                position += replacement.size();
            }
            return path;
        }

        bool hasRankToken(const std::string &path)
        {
            return path.find("{rank}") != std::string::npos;
        }

        bool isExportRequested()
        {
            return exportPathFromEnv("LLAMINAR_PERF_STATS_JSON", paths::defaultPerfStatsJsonPath().c_str()).size() > 0 ||
                   exportPathFromEnv("LLAMINAR_PERF_STATS_CSV", paths::defaultPerfStatsCsvPath().c_str()).size() > 0 ||
                   isSummaryRequested();
        }

        const std::vector<std::string> &filterListFromEnv()
        {
            thread_local bool initialized = false;
            thread_local std::string cached_value;
            thread_local std::vector<std::string> filters;
            const char *env = DebugEnv::envValue("LLAMINAR_PERF_STATS_FILTER");
            const std::string_view current = env ? std::string_view(env)
                                                 : std::string_view{};
            if (initialized && current == cached_value)
                return filters;

            initialized = true;
            cached_value.assign(current);
            filters.clear();
            if (cached_value.empty())
                return filters;

            std::stringstream stream(cached_value);
            std::string item;
            while (std::getline(stream, item, ','))
            {
                item = trim(item);
                if (!item.empty())
                    filters.push_back(std::move(item));
            }
            return filters;
        }

        bool filterRequestsStageGpuTiming()
        {
            if (!isExportRequested())
                return false;

            const auto &filters = filterListFromEnv();
            return std::any_of(filters.begin(), filters.end(), [](const std::string &filter)
                               {
                                   return filter == "stage_gpu" ||
                                          filter == "stage_gpu.*" ||
                                          filter.starts_with("stage_gpu.") ||
                                          filter == "mtp_stage_gpu" ||
                                          filter == "mtp_stage_gpu.*" ||
                                          filter.starts_with("mtp_stage_gpu.");
                               });
        }

        /**
         * @brief Return whether the export filter explicitly requests CPU stages.
         *
         * Exporting an unrelated PerfStats family must not inject two
         * clock-and-map operations around every CPU graph node.  Stage timing
         * is therefore activated by its own domains rather than by the broad
         * collector enablement gate.
         */
        bool filterRequestsStageCpuTiming()
        {
            if (!isExportRequested())
                return false;

            const auto &filters = filterListFromEnv();
            return std::any_of(filters.begin(), filters.end(), [](const std::string &filter)
                               {
                                   return filter == "stage_cpu" ||
                                          filter == "stage_cpu.*" ||
                                          filter.starts_with("stage_cpu.") ||
                                          filter == "stage_cpu_detail" ||
                                          filter == "stage_cpu_detail.*" ||
                                          filter.starts_with("stage_cpu_detail.");
                               });
        }

        bool perfStatsCpuStageTimingRequested()
        {
            return legacyUnifiedProfilingRequested() ||
                   isTruthyEnvValue(DebugEnv::envValue("LLAMINAR_PERF_STATS_CPU_STAGE_TIMING")) ||
                   filterRequestsStageCpuTiming();
        }

        bool perfStatsGpuStageTimingRequested()
        {
            return legacyUnifiedProfilingRequested() ||
                   isTruthyEnvValue(DebugEnv::envValue("LLAMINAR_PERF_STATS_GPU_STAGE_TIMING")) ||
                   filterRequestsStageGpuTiming();
        }

        /** @return Whether either live legacy GPU timing switch is enabled. */
        bool gpuStageTimingEnvRequested();

        /**
         * @brief Parse every environment-owned PerfStats decision exactly once.
         * @return Complete immutable policy ready for release publication.
         */
        PerfStatsCollectionPolicy buildCollectionPolicy()
        {
            const bool legacy_profile = legacyUnifiedProfilingRequested();
            const bool cpu_stage_timing =
                debugEnv().profile.enabled ||
                perfStatsCpuStageTimingRequested();
            const bool gpu_stage_timing =
                debugEnv().gpu_stage_timing ||
                debugEnv().profile.enabled ||
                gpuStageTimingEnvRequested() ||
                perfStatsGpuStageTimingRequested();
            const bool summary_requested = isSummaryRequested();
            const bool json_requested =
                !exportPathFromEnv(
                     "LLAMINAR_PERF_STATS_JSON",
                     paths::defaultPerfStatsJsonPath().c_str())
                     .empty();
            const bool csv_requested =
                !exportPathFromEnv(
                     "LLAMINAR_PERF_STATS_CSV",
                     paths::defaultPerfStatsCsvPath().c_str())
                     .empty();

            PerfStatsCollectionPolicy policy;
            policy.cpu_stage_timing = cpu_stage_timing;
            policy.gpu_stage_timing = gpu_stage_timing;
            /* A filter-derived timing request turns on the relevant clocks but
             * must retain its exact domain/name selection. Only the explicit
             * family switches override a narrower filter. */
            policy.collect_cpu_stage_family =
                isTruthyEnvValue(DebugEnv::envValue(
                    "LLAMINAR_PERF_STATS_CPU_STAGE_TIMING"));
            policy.collect_gpu_stage_family =
                debugEnv().gpu_stage_timing ||
                gpuStageTimingEnvRequested() ||
                isTruthyEnvValue(DebugEnv::envValue(
                    "LLAMINAR_PERF_STATS_GPU_STAGE_TIMING"));
            policy.filters = filterListFromEnv();
            policy.enabled = debugEnv().profile.enabled || legacy_profile ||
                             cpu_stage_timing || gpu_stage_timing ||
                             summary_requested || json_requested ||
                             csv_requested;
            /* Legacy profiling explicitly means every historical family. An
             * otherwise enabled unfiltered export retains the same contract. */
            policy.collect_all_domains =
                debugEnv().profile.enabled || legacy_profile ||
                (policy.enabled && policy.filters.empty());
            return policy;
        }

        /**
         * @brief Publish one process-lifetime policy generation.
         * @param force Replace an existing generation when true.
         * @return The currently published immutable policy.
         */
        const PerfStatsCollectionPolicy &publishCollectionPolicy(bool force)
        {
            auto &authority = policyAuthority();
            std::lock_guard<std::mutex> lock(authority.publication_mutex);
            if (!force)
            {
                if (const auto *existing = authority.published.load(
                        std::memory_order_acquire))
                {
                    return *existing;
                }
            }

            auto policy = std::make_unique<const PerfStatsCollectionPolicy>(
                buildCollectionPolicy());
            const auto *const published = policy.get();
            authority.generations.push_back(std::move(policy));
            authority.published.store(published, std::memory_order_release);
            return *published;
        }

        /** @return Current policy, lazily initialized before its first use. */
        const PerfStatsCollectionPolicy &collectionPolicy()
        {
            auto &authority = policyAuthority();
            if (const auto *published = authority.published.load(
                    std::memory_order_acquire))
            {
                return *published;
            }
            return publishCollectionPolicy(/*force=*/false);
        }

        /**
         * @brief Return whether GPU stage timing is requested by the live process environment.
         *
         * Several unit-test binaries link `PerfStatsCollector` from `libllaminar2_core.so`
         * while their small RAII environment guards call the inline `mutableDebugEnv()`
         * accessor from the executable image.  Reading the live environment here keeps
         * this diagnostic gate coherent across shared-library and test-executable
         * boundaries, and it also mirrors how command-line profiling tools toggle the
         * feature immediately before launching a process.
         */
        bool gpuStageTimingEnvRequested()
        {
            return isTruthyEnvValue(DebugEnv::envValue("LLAMINAR_GPU_STAGE_TIMING")) ||
                   isTruthyEnvValue(DebugEnv::envValue("LLAMINAR_GPU_STAGE_TIMING_DETAIL"));
        }

        /**
         * @brief Test a retained map key before copying its strings and tags.
         *
         * Snapshot polling often asks for one small control-plane domain while
         * stage diagnostics retain hundreds of thousands of distinct tagged
         * records. Filtering the immutable key first keeps those unrelated
         * records out of the collector's critical section copy cost.
         */
        bool keyMatchesFilters(
            const PerfStatKey &key,
            const std::vector<std::string> &filters)
        {
            if (filters.empty())
                return true;
            for (const auto &filter : filters)
            {
                if (filter == "*" || filter == "all" ||
                    key.domain == filter)
                {
                    return true;
                }
                const std::string qualified = key.domain + "." + key.name;
                if (qualified == filter ||
                    qualified.starts_with(filter + "."))
                {
                    return true;
                }
            }
            return false;
        }

        const char *kindName(PerfStatRecord::Kind kind)
        {
            switch (kind)
            {
            case PerfStatRecord::Kind::Counter:
                return "counter";
            case PerfStatRecord::Kind::Timer:
                return "timer";
            case PerfStatRecord::Kind::OrderedSequence:
                return "ordered_sequence";
            }
            return "unknown";
        }

        /** Fold one integer into an architecture-independent FNV-style lane. */
        void mixSequenceWord(
            uint64_t &digest,
            uint64_t word,
            uint64_t prime) noexcept
        {
            // Select bytes explicitly so a big-endian host produces the same
            // evidence as the little-endian machines used in production.
            for (unsigned byte = 0; byte < sizeof(word); ++byte)
            {
                digest ^= (word >> (byte * 8u)) & 0xffu;
                digest *= prime;
            }
        }

        /** Append one delimited step to both independent digest lanes. */
        void appendSequenceStep(
            PerfStatAccumulator &record,
            std::span<const uint64_t> words) noexcept
        {
            constexpr uint64_t kLowOffset = 14695981039346656037ull;
            constexpr uint64_t kLowPrime = 1099511628211ull;
            constexpr uint64_t kHighOffset = 7809847782465536322ull;
            constexpr uint64_t kHighPrime = 14029467366897019727ull;
            constexpr uint64_t kStepBegin = 0x6c6c616d696e6172ull;
            constexpr uint64_t kStepEnd = 0x73657175656e6365ull;

            if (record.count == 0u)
            {
                record.sequence_digest_lo = kLowOffset;
                record.sequence_digest_hi = kHighOffset;
            }
            mixSequenceWord(
                record.sequence_digest_lo,
                kStepBegin ^ static_cast<uint64_t>(words.size()),
                kLowPrime);
            mixSequenceWord(
                record.sequence_digest_hi,
                ~kStepBegin ^ static_cast<uint64_t>(words.size()),
                kHighPrime);
            for (const uint64_t word : words)
            {
                mixSequenceWord(record.sequence_digest_lo, word, kLowPrime);
                mixSequenceWord(record.sequence_digest_hi, ~word, kHighPrime);
            }
            mixSequenceWord(record.sequence_digest_lo, kStepEnd, kLowPrime);
            mixSequenceWord(record.sequence_digest_hi, ~kStepEnd, kHighPrime);
            record.sequence_word_count += static_cast<uint64_t>(words.size());
        }

        /** @brief Retain exact extrema using one fixed-width vector pair per counter family. */
        void observeSequenceRanges(PerfStatAccumulator &record,
            std::span<const uint64_t> words)
        {
            if (record.count == 0u)
            {
                record.sequence_minimum_words.assign(words.begin(), words.end());
                record.sequence_maximum_words.assign(words.begin(), words.end());
                return;
            }
            size_t index = 0;
            for (const auto word : words)
            {
                record.sequence_minimum_words[index] = std::min(record.sequence_minimum_words[index], word);
                record.sequence_maximum_words[index] = std::max(record.sequence_maximum_words[index], word);
                ++index;
            }
        }

        /** @brief Serialize integer observations without rounding large generation identities. */
        std::string sequenceWordsJson(const std::vector<uint64_t> &words)
        {
            std::ostringstream out;
            out << '[';
            for (size_t index = 0; index < words.size(); ++index)
                out << (index ? "," : "") << words[index];
            out << ']';
            return out.str();
        }

        std::string jsonEscape(const std::string &value)
        {
            std::ostringstream out;
            for (char ch : value)
            {
                switch (ch)
                {
                case '\\':
                    out << "\\\\";
                    break;
                case '"':
                    out << "\\\"";
                    break;
                case '\n':
                    out << "\\n";
                    break;
                case '\r':
                    out << "\\r";
                    break;
                case '\t':
                    out << "\\t";
                    break;
                default:
                    out << ch;
                    break;
                }
            }
            return out.str();
        }

        std::string csvEscape(const std::string &value)
        {
            if (value.find_first_of(",\"\n\r") == std::string::npos)
                return value;
            std::string escaped = "\"";
            for (char ch : value)
            {
                if (ch == '"')
                    escaped += "\"\"";
                else
                    escaped += ch;
            }
            escaped += "\"";
            return escaped;
        }

        std::string tagsToCsv(const PerfStatsCollector::Tags &tags)
        {
            std::ostringstream out;
            bool first = true;
            for (const auto &[key, value] : tags)
            {
                if (!first)
                    out << ';';
                out << key << '=' << value;
                first = false;
            }
            return out.str();
        }

        std::string tagsToDisplay(const PerfStatsCollector::Tags &tags)
        {
            const std::string value = tagsToCsv(tags);
            if (value.size() <= 48)
                return value;
            return value.substr(0, 45) + "...";
        }

        bool writeTextFile(const std::string &path, const std::string &contents)
        {
            if (path.empty())
                return false;

            std::error_code ec;
            const std::filesystem::path fs_path(path);
            if (fs_path.has_parent_path())
                std::filesystem::create_directories(fs_path.parent_path(), ec);

            std::ofstream out(path, std::ios::out | std::ios::trunc);
            if (!out.is_open())
            {
                LOG_WARN("[PerfStatsCollector] Failed to open output path '" << path << "'");
                return false;
            }
            out << contents;
            return true;
        }
        /** @brief Mutate the sole counter map for bound, ordinary and batched producers.
         * @param key Original complete semantic key; no caller retains an accumulator.
         * @param batch Actual observation count and summed value.
         * @throws std::invalid_argument If an empty batch claims a nonzero value.
         * @throws std::logic_error If an existing family requires sequence evidence.
         * @throws std::overflow_error Before changing an existing overflowing count.
         */
        void addCounterObservationBatch(const PerfStatKey &key,
            PerfStatsCollector::CounterObservationBatch batch)
        {
            if (batch.observations == 0)
            {
                if (batch.value != 0.0)
                    throw std::invalid_argument("An empty counter observation batch has a nonzero value");
                return;
            }
            if (!PerfStatsCollector::isRecordFamilyEnabled(key.domain, key.name))
                return;
            auto &s = state();
            std::lock_guard<std::mutex> lock(s.mutex);
            auto entry = s.records.try_emplace(key).first;
            auto &record = entry->second;
            if (record.sequence_word_count != 0u)
                throw std::logic_error("PerfStats counter family omitted its lifecycle evidence");
            if (batch.observations > std::numeric_limits<uint64_t>::max() - record.count)
                throw std::overflow_error("PerfStats counter observation count overflow");
            record.kind = PerfStatRecord::Kind::Counter;
            record.count += batch.observations;
            record.value += batch.value;
            ++s.version;
        }

    } // namespace

    /** @brief Stable metadata only; the collector owns all mutable accumulators. */
    struct PerfStatsCollector::CounterIdentity::Impl
    {
        PerfStatKey key;
    };

    PerfStatsCollector::CounterIdentity PerfStatsCollector::bindCounter(
        std::string domain, std::string name, std::string phase,
        std::string device, Tags tags)
    {
        if (domain.empty() || name.empty())
            throw std::invalid_argument("Counter identity requires domain and name");
        return CounterIdentity(std::make_shared<const CounterIdentity::Impl>(
            CounterIdentity::Impl{PerfStatKey{PerfStatRecord::Kind::Counter,
                std::move(domain), std::move(name), std::move(phase),
                std::move(device), std::move(tags)}}));
    }

    void PerfStatsCollector::addCounter(const CounterIdentity &identity, double value)
    {
        addCounter(identity, CounterObservationBatch{.observations=1u, .value=value});
    }

    void PerfStatsCollector::addCounter(const CounterIdentity &identity, CounterObservationBatch batch)
    {
        if (!identity.impl_)
            throw std::invalid_argument("Counter identity has been moved from");
        addCounterObservationBatch(identity.impl_->key, batch);
    }

    bool PerfStatsCollector::isEnabled()
    {
        return collectionPolicy().enabled;
    }

    bool PerfStatsCollector::isDomainEnabled(std::string_view domain)
    {
        return collectionPolicy().requestsDomain(domain);
    }

    bool PerfStatsCollector::isRecordFamilyEnabled(std::string_view domain, std::string_view name)
    {
        const auto& policy=collectionPolicy();
        if(name.empty() || !policy.requestsDomain(domain))return false;
        if(policy.collect_all_domains ||
           ((domain=="stage_cpu" || domain=="stage_cpu_detail") && policy.collect_cpu_stage_family) ||
           ((domain=="stage_gpu" || domain=="mtp_stage_gpu") && policy.collect_gpu_stage_family))return true;
        for(const auto& filter:policy.filters) {
            if(filter=="*" || filter=="all" || filter==domain)return true;
            if(filter.size()>domain.size() && filter.starts_with(domain) && filter[domain.size()]=='.') {
                const auto requested=std::string_view(filter).substr(domain.size()+1u);
                if(name==requested || (name.size()>requested.size() && name.starts_with(requested) &&
                   name[requested.size()]=='.'))return true;
            }
        }
        return false;
    }

    bool PerfStatsCollector::cpuStageTimingEnabled()
    {
        return collectionPolicy().cpu_stage_timing;
    }

    bool PerfStatsCollector::gpuStageEventTimingEnabled()
    {
        return collectionPolicy().gpu_stage_timing;
    }

    void PerfStatsCollector::reloadConfigurationFromEnvironment()
    {
        (void)publishCollectionPolicy(/*force=*/true);
    }

    void PerfStatsCollector::reset()
    {
        reloadConfigurationFromEnvironment();
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.records.clear();
        ++s.version;
        s.json_version = 0;
        s.csv_version = 0;
        s.summary_version = 0;
    }

    void PerfStatsCollector::resetPreservingDomains(
        const std::vector<std::string> &domains_to_preserve)
    {
        resetPreserving(domains_to_preserve, {});
    }

    void PerfStatsCollector::resetPreserving(
        const std::vector<std::string> &domains_to_preserve,
        const std::vector<RecordFamily> &record_families_to_preserve)
    {
        if (domains_to_preserve.empty() &&
            record_families_to_preserve.empty())
        {
            reset();
            return;
        }

        reloadConfigurationFromEnvironment();
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        for (auto it = s.records.begin(); it != s.records.end();)
        {
            const bool preserve_domain =
                std::find(domains_to_preserve.begin(),
                          domains_to_preserve.end(),
                          it->first.domain) != domains_to_preserve.end();
            const bool preserve_record_family =
                std::any_of(
                    record_families_to_preserve.begin(),
                    record_families_to_preserve.end(),
                    [&](const RecordFamily &family)
                    {
                        return family.domain == it->first.domain &&
                               family.name == it->first.name;
                    });
            const bool preserve = preserve_domain || preserve_record_family;
            if (preserve)
                ++it;
            else
                it = s.records.erase(it);
        }
        ++s.version;
        s.json_version = 0;
        s.csv_version = 0;
        s.summary_version = 0;
    }

    void PerfStatsCollector::addCounter(
        std::string domain,
        std::string name,
        double value,
        std::string phase,
        std::string device,
        Tags tags)
    {
        addCounter(std::move(domain), std::move(name),
            CounterObservationBatch{.observations = 1u, .value = value},
            std::move(phase), std::move(device), std::move(tags));
    }

    void PerfStatsCollector::addCounter(std::string domain, std::string name,
        CounterObservationBatch batch, std::string phase, std::string device, Tags tags)
    {
        const PerfStatKey key{PerfStatRecord::Kind::Counter, std::move(domain),
            std::move(name), std::move(phase), std::move(device), std::move(tags)};
        addCounterObservationBatch(key, batch);
    }

    /** @brief Shared collector mutation for both cold-bound and ordinary sequence counters.
     * @param key Original immutable counter dimensions, prepared by the existing caller API.
     * @param value Completed observation increment.
     * @param words Nonempty fixed lifecycle schema, already validated before locking.
     * @throws std::logic_error For incompatible prior sequence dimensions, before mutation.
     */
    static void addCounterSequence(const PerfStatKey& key,double value,std::initializer_list<uint64_t> words)
    {
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        auto &record = s.records[key];
        // A family chooses its word schema once. Missing or differently shaped
        // observations cannot silently authenticate only part of the event stream.
        if (record.count != 0u &&
            (record.sequence_word_count / record.count != words.size() ||
             record.sequence_word_count % record.count != 0u))
            throw std::logic_error("PerfStats counter family changed its lifecycle evidence schema");
        record.kind = PerfStatRecord::Kind::Counter;
        observeSequenceRanges(record, words);
        appendSequenceStep(record, words);
        ++record.count;
        record.value += value;
        ++s.version;
    }

    void PerfStatsCollector::addCounterWithSequence(
        std::string domain,std::string name,double value,std::initializer_list<uint64_t> words,
        std::string phase,std::string device,Tags tags)
    {
        if(!isRecordFamilyEnabled(domain,name))return;
        if(words.size()==0u)throw std::invalid_argument("PerfStats counter sequence requires lifecycle words");
        const PerfStatKey key{PerfStatRecord::Kind::Counter,std::move(domain),std::move(name),
            std::move(phase),std::move(device),std::move(tags)};
        addCounterSequence(key,value,words);
    }
    void PerfStatsCollector::addCounterWithSequence(const CounterIdentity& identity,double value,
        std::initializer_list<uint64_t> words)
    {
        if(!identity.impl_)throw std::invalid_argument("Counter identity has been moved from");
        if(!isRecordFamilyEnabled(identity.impl_->key.domain,identity.impl_->key.name))return;
        if(words.size()==0u)throw std::invalid_argument("PerfStats counter sequence requires lifecycle words");
        addCounterSequence(identity.impl_->key,value,words);
    }

    bool PerfStatsCollector::matchesCounterSequence(const PerfStatRecord &record,
        std::span<const uint64_t> words, std::size_t words_per_step)
    {
        if (record.kind != PerfStatRecord::Kind::Counter || words.empty() || words_per_step == 0 ||
            words.size() % words_per_step != 0 || record.count != words.size() / words_per_step ||
            record.sequence_word_count != words.size())
            return false;

        PerfStatAccumulator expected;
        for (std::size_t offset = 0; offset < words.size(); offset += words_per_step)
        {
            const auto step = words.subspan(offset, words_per_step);
            observeSequenceRanges(expected, step);
            appendSequenceStep(expected, step);
            ++expected.count;
        }
        return record.sequence_digest_lo == expected.sequence_digest_lo &&
            record.sequence_digest_hi == expected.sequence_digest_hi &&
            record.sequence_minimum_words == expected.sequence_minimum_words &&
            record.sequence_maximum_words == expected.sequence_maximum_words;
    }

    void PerfStatsCollector::recordTimingNs(
        std::string domain,
        std::string name,
        uint64_t duration_ns,
        std::string phase,
        std::string device,
        Tags tags)
    {
        if (!isRecordFamilyEnabled(domain, name))
            return;

        PerfStatKey key;
        key.kind = PerfStatRecord::Kind::Timer;
        key.domain = std::move(domain);
        key.name = std::move(name);
        key.phase = std::move(phase);
        key.device = std::move(device);
        key.tags = std::move(tags);

        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        auto &record = s.records[key];
        if (record.sequence_word_count != 0u)
            throw std::logic_error("PerfStats timer family omitted its lifecycle evidence");
        record.kind = PerfStatRecord::Kind::Timer;
        record.count += 1;
        record.total_ns += duration_ns;
        record.min_ns = std::min(record.min_ns, duration_ns);
        record.max_ns = std::max(record.max_ns, duration_ns);
        ++s.version;
    }

    void PerfStatsCollector::recordTimingNsWithSequence(
        std::string domain, std::string name, uint64_t duration_ns,
        std::initializer_list<uint64_t> words,
        std::string phase, std::string device, Tags tags)
    {
        if (!isRecordFamilyEnabled(domain, name))
            return;
        if (words.size() == 0u)
            throw std::invalid_argument("PerfStats timer sequence requires lifecycle words");
        PerfStatKey key{PerfStatRecord::Kind::Timer, std::move(domain),
            std::move(name), std::move(phase), std::move(device), std::move(tags)};
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        auto &record = s.records[key];
        if (record.count != 0u &&
            (record.sequence_word_count / record.count != words.size() ||
             record.sequence_word_count % record.count != 0u))
            throw std::logic_error("PerfStats timer family changed its lifecycle evidence schema");
        record.kind = PerfStatRecord::Kind::Timer;
        observeSequenceRanges(record, words);
        appendSequenceStep(record, words);
        ++record.count;
        record.total_ns += duration_ns;
        record.min_ns = std::min(record.min_ns, duration_ns);
        record.max_ns = std::max(record.max_ns, duration_ns);
        ++s.version;
    }

    void PerfStatsCollector::recordOrderedSequenceStep(
        std::string domain,
        std::string name,
        std::initializer_list<uint64_t> words,
        std::string phase,
        std::string device,
        Tags tags)
    {
        if (!isRecordFamilyEnabled(domain, name))
            return;
        if (words.size() == 0u)
        {
            throw std::invalid_argument(
                "PerfStats ordered sequence steps require at least one word");
        }

        PerfStatKey key;
        key.kind = PerfStatRecord::Kind::OrderedSequence;
        key.domain = std::move(domain);
        key.name = std::move(name);
        key.phase = std::move(phase);
        key.device = std::move(device);
        key.tags = std::move(tags);

        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        auto &record = s.records[key];
        record.kind = PerfStatRecord::Kind::OrderedSequence;
        appendSequenceStep(record, words);
        ++record.count;
        record.value += 1.0;
        ++s.version;
    }

    std::vector<PerfStatRecord> PerfStatsCollector::snapshot(
        const std::vector<std::string> &filters)
    {
        std::vector<PerfStatRecord> result;
        auto &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto append_record = [&result](
                                       const PerfStatKey &key,
                                       const PerfStatAccumulator &acc)
        {
            PerfStatRecord record;
            record.kind = key.kind;
            record.domain = key.domain;
            record.name = key.name;
            record.phase = key.phase;
            record.device = key.device;
            record.tags = key.tags;
            record.count = acc.count;
            record.value = acc.value;
            record.total_ns = acc.total_ns;
            record.min_ns = acc.min_ns == std::numeric_limits<uint64_t>::max() ? 0 : acc.min_ns;
            record.max_ns = acc.max_ns;
            record.sequence_word_count = acc.sequence_word_count;
            record.sequence_digest_lo = acc.sequence_digest_lo;
            record.sequence_digest_hi = acc.sequence_digest_hi;
            record.sequence_minimum_words = acc.sequence_minimum_words;
            record.sequence_maximum_words = acc.sequence_maximum_words;
            result.push_back(std::move(record));
        };

        /*
         * PerfStatKey is ordered by kind and then domain. A single unqualified
         * filter therefore has one exact contiguous range per record kind.
         * This is the latency-sensitive path used by background-protocol
         * polling and avoids scanning or copying unrelated stage evidence.
         */
        if (filters.size() == 1u && filters.front() != "*" &&
            filters.front() != "all" &&
            filters.front().find('.') == std::string::npos)
        {
            const std::string &domain = filters.front();
            for (const auto kind : {
                     PerfStatRecord::Kind::Counter,
                     PerfStatRecord::Kind::Timer,
                     PerfStatRecord::Kind::OrderedSequence})
            {
                PerfStatKey lower;
                lower.kind = kind;
                lower.domain = domain;
                auto record = s.records.lower_bound(lower);
                while (record != s.records.end() &&
                       record->first.kind == kind &&
                       record->first.domain == domain)
                {
                    append_record(record->first, record->second);
                    ++record;
                }
            }
            return result;
        }

        result.reserve(s.records.size());
        for (const auto &[key, acc] : s.records)
        {
            if (!keyMatchesFilters(key, filters))
                continue;
            append_record(key, acc);
        }
        return result;
    }

    std::string PerfStatsCollector::jsonString(const std::vector<std::string> &filters)
    {
        const auto records = snapshot(filters);
        std::ostringstream out;
        out << "{\n";
        out << "  \"schema\": \"llaminar.perf_stats.v1\",\n";
        out << "  \"records\": [\n";
        for (size_t i = 0; i < records.size(); ++i)
        {
            const auto &record = records[i];
            const double total_ms = static_cast<double>(record.total_ns) / 1.0e6;
            const double avg_us = record.count > 0
                                      ? (static_cast<double>(record.total_ns) / static_cast<double>(record.count)) / 1.0e3
                                      : 0.0;
            const double min_us = static_cast<double>(record.min_ns) / 1.0e3;
            const double max_us = static_cast<double>(record.max_ns) / 1.0e3;

            out << "    {\n";
            out << "      \"kind\": \"" << kindName(record.kind) << "\",\n";
            out << "      \"domain\": \"" << jsonEscape(record.domain) << "\",\n";
            out << "      \"name\": \"" << jsonEscape(record.name) << "\",\n";
            out << "      \"phase\": \"" << jsonEscape(record.phase) << "\",\n";
            out << "      \"device\": \"" << jsonEscape(record.device) << "\",\n";
            out << "      \"tags\": {";
            bool first_tag = true;
            for (const auto &[key, value] : record.tags)
            {
                if (!first_tag)
                    out << ", ";
                out << "\"" << jsonEscape(key) << "\": \"" << jsonEscape(value) << "\"";
                first_tag = false;
            }
            out << "},\n";
            out << "      \"count\": " << record.count << ",\n";
            out << "      \"value\": " << std::setprecision(17) << record.value << ",\n";
            out << "      \"total_ns\": " << record.total_ns << ",\n";
            out << "      \"total_ms\": " << std::setprecision(17) << total_ms << ",\n";
            out << "      \"avg_us\": " << std::setprecision(17) << avg_us << ",\n";
            out << "      \"min_us\": " << std::setprecision(17) << min_us << ",\n";
            out << "      \"max_us\": " << std::setprecision(17) << max_us << ",\n";
            out << "      \"sequence_minimum_words\": " << sequenceWordsJson(record.sequence_minimum_words) << ",\n";
            out << "      \"sequence_maximum_words\": " << sequenceWordsJson(record.sequence_maximum_words) << ",\n";
            out << "      \"sequence_word_count\": "
                << record.sequence_word_count << ",\n";
            out << "      \"sequence_digest_lo\": "
                << record.sequence_digest_lo << ",\n";
            out << "      \"sequence_digest_hi\": "
                << record.sequence_digest_hi << "\n";
            out << "    }" << (i + 1 == records.size() ? "\n" : ",\n");
        }
        out << "  ]\n";
        out << "}\n";
        return out.str();
    }

    std::string PerfStatsCollector::csvString(const std::vector<std::string> &filters)
    {
        const auto records = snapshot(filters);
        std::ostringstream out;
        out << "kind,domain,name,phase,device,tags,count,value,total_ns,total_ms,avg_us,min_us,max_us,sequence_word_count,sequence_digest_lo,sequence_digest_hi,sequence_minimum_words,sequence_maximum_words\n";
        for (const auto &record : records)
        {
            const double total_ms = static_cast<double>(record.total_ns) / 1.0e6;
            const double avg_us = record.count > 0
                                      ? (static_cast<double>(record.total_ns) / static_cast<double>(record.count)) / 1.0e3
                                      : 0.0;
            const double min_us = static_cast<double>(record.min_ns) / 1.0e3;
            const double max_us = static_cast<double>(record.max_ns) / 1.0e3;

            out << kindName(record.kind) << ','
                << csvEscape(record.domain) << ','
                << csvEscape(record.name) << ','
                << csvEscape(record.phase) << ','
                << csvEscape(record.device) << ','
                << csvEscape(tagsToCsv(record.tags)) << ','
                << record.count << ','
                << std::setprecision(17) << record.value << ','
                << record.total_ns << ','
                << std::setprecision(17) << total_ms << ','
                << std::setprecision(17) << avg_us << ','
                << std::setprecision(17) << min_us << ','
                << std::setprecision(17) << max_us << ','
                << record.sequence_word_count << ','
                << record.sequence_digest_lo << ','
                << record.sequence_digest_hi << ','
                << csvEscape(sequenceWordsJson(record.sequence_minimum_words)) << ','
                << csvEscape(sequenceWordsJson(record.sequence_maximum_words)) << '\n';
        }
        return out.str();
    }

    std::string PerfStatsCollector::summaryString(
        const std::vector<std::string> &filters,
        size_t max_records)
    {
        auto records = snapshot(filters);
        if (records.empty())
            return {};

        std::sort(records.begin(), records.end(), [](const auto &a, const auto &b)
                  {
                      const uint64_t a_weight =
                          a.kind == PerfStatRecord::Kind::Timer ? a.total_ns : static_cast<uint64_t>(a.value);
                      const uint64_t b_weight =
                          b.kind == PerfStatRecord::Kind::Timer ? b.total_ns : static_cast<uint64_t>(b.value);
                      if (a_weight != b_weight)
                          return a_weight > b_weight;
                      return std::tie(a.domain, a.name, a.phase, a.device, a.tags) <
                             std::tie(b.domain, b.name, b.phase, b.device, b.tags);
                  });

        if (max_records == 0)
            max_records = records.size();

        fort::utf8_table table;
        table.set_border_style(FT_DOUBLE2_STYLE);

        {
            std::ostringstream title;
            title << "UNIFIED PERF STATS";
            if (!filters.empty())
            {
                title << " [";
                for (size_t i = 0; i < filters.size(); ++i)
                {
                    if (i > 0)
                        title << ",";
                    title << filters[i];
                }
                title << "]";
            }
            table << title.str() << "" << "" << "" << "" << "" << "" << "" << fort::endr;
            table[0][0].set_cell_span(8);
            table[0][0].set_cell_text_align(fort::text_align::center);
        }

        table << fort::header
              << "Kind" << "Metric" << "Phase" << "Device" << "Count"
              << "Value/Total" << "Avg" << "Tags" << fort::endr;

        table.column(0).set_cell_text_align(fort::text_align::left);
        table.column(1).set_cell_text_align(fort::text_align::left);
        table.column(2).set_cell_text_align(fort::text_align::left);
        table.column(3).set_cell_text_align(fort::text_align::left);
        table.column(4).set_cell_text_align(fort::text_align::right);
        table.column(5).set_cell_text_align(fort::text_align::right);
        table.column(6).set_cell_text_align(fort::text_align::right);
        table.column(7).set_cell_text_align(fort::text_align::left);

        auto fmt_ms = [](double ms)
        {
            std::ostringstream out;
            out << std::fixed << std::setprecision(3) << ms << " ms";
            return out.str();
        };
        auto fmt_us = [](double us)
        {
            std::ostringstream out;
            out << std::fixed << std::setprecision(2) << us << " us";
            return out.str();
        };
        auto fmt_value = [](double value)
        {
            std::ostringstream out;
            out << std::setprecision(10) << value;
            return out.str();
        };

        const size_t display_count = std::min(records.size(), max_records);
        for (size_t i = 0; i < display_count; ++i)
        {
            const auto &record = records[i];
            const std::string metric = record.domain + "." + record.name;
            if (record.kind == PerfStatRecord::Kind::Timer)
            {
                const double total_ms = static_cast<double>(record.total_ns) / 1.0e6;
                const double avg_us = record.count > 0
                                          ? (static_cast<double>(record.total_ns) / static_cast<double>(record.count)) / 1.0e3
                                          : 0.0;
                table << "timer"
                      << metric
                      << record.phase
                      << record.device
                      << std::to_string(record.count)
                      << fmt_ms(total_ms)
                      << fmt_us(avg_us)
                      << tagsToDisplay(record.tags)
                      << fort::endr;
            }
            else if (record.kind == PerfStatRecord::Kind::Counter)
            {
                const double avg = record.count > 0
                                       ? record.value / static_cast<double>(record.count)
                                       : 0.0;
                table << "counter"
                      << metric
                      << record.phase
                      << record.device
                      << std::to_string(record.count)
                      << fmt_value(record.value)
                      << fmt_value(avg)
                      << tagsToDisplay(record.tags)
                      << fort::endr;
            }
            else
            {
                std::ostringstream digest;
                digest << std::hex << record.sequence_digest_hi << ':'
                       << record.sequence_digest_lo;
                table << "sequence"
                      << metric
                      << record.phase
                      << record.device
                      << std::to_string(record.count)
                      << digest.str()
                      << std::to_string(record.sequence_word_count) + " words"
                      << tagsToDisplay(record.tags)
                      << fort::endr;
            }
        }

        if (records.size() > display_count)
        {
            table << fort::separator;
            table << "..."
                  << ("and " + std::to_string(records.size() - display_count) + " more records")
                  << "" << "" << "" << "" << "" << "" << fort::endr;
        }

        std::ostringstream out;
        out << table.to_string();
        return out.str();
    }

    bool PerfStatsCollector::writeJson(
        const std::string &path,
        const std::vector<std::string> &filters)
    {
        return writeTextFile(path, jsonString(filters));
    }

    bool PerfStatsCollector::writeCsv(
        const std::string &path,
        const std::vector<std::string> &filters)
    {
        return writeTextFile(path, csvString(filters));
    }

    void PerfStatsCollector::printSummary(
        const std::vector<std::string> &filters,
        size_t max_records)
    {
        const std::string summary = summaryString(filters, max_records);
        if (!summary.empty())
            std::cout << summary << std::flush;
    }

    std::string PerfStatsCollector::jsonExportPath()
    {
        const int rank = Logger::getInstance().getRank();
        auto path = exportPathFromEnv("LLAMINAR_PERF_STATS_JSON", paths::defaultPerfStatsJsonPath().c_str());
        if (rank > 0 && !hasRankToken(path))
            return {};
        return expandRankToken(std::move(path), rank);
    }

    bool PerfStatsCollector::flushFromEnv()
    {
        const int rank = Logger::getInstance().getRank();

        if (legacyUnifiedProfilingRequested())
        {
            static std::once_flag warning_once;
            std::call_once(
                warning_once,
                []
                {
                    LOG_WARN(
                        "[PerfStatsCollector] LLAMINAR_PROFILING is deprecated "
                        "and now aliases graph-safe PerfStats collection. Use "
                        "LLAMINAR_PERF_STATS_SUMMARY=1 and "
                        "LLAMINAR_PERF_STATS_GPU_STAGE_TIMING=1, optionally "
                        "with LLAMINAR_PERF_STATS_JSON/CSV. The deprecated "
                        "switch no longer changes graph capture or executor "
                        "topology.");
                });
        }

        const std::string json_path = jsonExportPath();
        std::string csv_path =
            exportPathFromEnv("LLAMINAR_PERF_STATS_CSV", paths::defaultPerfStatsCsvPath().c_str());
        const bool csv_is_rank_qualified = hasRankToken(csv_path);
        if (rank > 0)
        {
            if (!csv_is_rank_qualified)
                csv_path.clear();
        }
        csv_path = expandRankToken(std::move(csv_path), rank);

        // Human-readable summaries remain a single rank-zero stream. Use a
        // rank-qualified JSON or CSV path when participant-local evidence is
        // required for TP/PP imbalance analysis.
        const bool summary_requested = rank <= 0 && isSummaryRequested();
        if (json_path.empty() && csv_path.empty() && !summary_requested)
            return true;

        const auto &filters = filterListFromEnv();
        auto &s = state();
        size_t version = 0;
        size_t json_version = 0;
        size_t csv_version = 0;
        size_t summary_version = 0;
        bool empty = true;
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            version = s.version;
            json_version = s.json_version;
            csv_version = s.csv_version;
            summary_version = s.summary_version;
            empty = s.records.empty();
        }
        if (empty)
            return true;

        bool ok = true;
        if (!json_path.empty() && json_version != version)
        {
            ok = writeJson(json_path, filters) && ok;
            if (ok)
            {
                std::lock_guard<std::mutex> lock(s.mutex);
                s.json_version = s.version;
            }
        }
        if (!csv_path.empty() && csv_version != version)
        {
            ok = writeCsv(csv_path, filters) && ok;
            if (ok)
            {
                std::lock_guard<std::mutex> lock(s.mutex);
                s.csv_version = s.version;
            }
        }
        if (summary_requested && summary_version != version)
        {
            printSummary(filters, summaryLimitFromEnv());
            std::lock_guard<std::mutex> lock(s.mutex);
            s.summary_version = s.version;
        }
        return ok;
    }

    PerfStatsCollector::ScopedTimer::ScopedTimer(
        std::string domain,
        std::string name,
        std::string phase,
        std::string device,
        Tags tags)
        : domain_(std::move(domain)),
          name_(std::move(name)),
          phase_(std::move(phase)),
          device_(std::move(device)),
          tags_(std::move(tags))
    {
        enabled_ = PerfStatsCollector::isRecordFamilyEnabled(domain_, name_);
        if (device_.empty() && ProfilingContext::hasDeviceContext())
            device_ = ProfilingContext::getCurrentDeviceKey();
        if (enabled_)
            start_ = Clock::now();
    }

    PerfStatsCollector::ScopedTimer::~ScopedTimer()
    {
        if (!enabled_)
            return;
        const auto end = Clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count();
        PerfStatsCollector::recordTimingNs(
            std::move(domain_),
            std::move(name_),
            ns > 0 ? static_cast<uint64_t>(ns) : 0,
            std::move(phase_),
            std::move(device_),
            std::move(tags_));
    }
} // namespace llaminar2
