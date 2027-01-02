/**
 * @file PlanningRequestCostModel.cpp
 * @brief Pure request composition over one bounded discovery-time measurement batch.
 *
 * Compute uses per-format source samples and independent streaming bandwidth.
 * State and scalar operations use explicitly qualified FP32 roofline proxies.
 * Same-class GPU prediction pooling removes short-sample placement noise without
 * rewriting raw endpoint evidence, physical admission or directed link costs.
 * Communication predictions retain physical endpoints and report when a native
 * group or host request/reply is a volume proxy rather than the exact production
 * protocol. Predictions never change that protocol, precision or placement.
 */
#include "PlanningRequestCostModel.h"
#include "AutomaticPlanningStartup.h"
#include "GPUServingDeclaration.h"
#include "PlanningForwardStateWork.h"
#include "PlanningImmutableLookupWork.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/CanonicalMoERouteRecord.h"
#include "execution/moe/MoEExpertShardCohort.h"
#include "execution/moe/MoEOverlayCapacityAdmission.h"
#include "execution/moe/MoEGroupedIntermediateExchangeABI.h"
#include "collective/DeviceCountedAllGather.h"
#include "interfaces/IMPIContext.h"
#include "loaders/WeightIdentity.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "utils/Logger.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace llaminar2
{
    namespace
    {
        /** @return Positive representable whole-byte payload for a fractional routing expectation. */
        size_t payload(double bytes)
        {
            if (!std::isfinite(bytes) || bytes < 0 ||
                static_cast<long double>(bytes) >= static_cast<long double>(std::numeric_limits<size_t>::max()))
                throw std::overflow_error("Planning request payload is not representable");
            // Even an expected empty packet participates in a control epoch.
            // This one-byte query charges the measured control floor, not a
            // fabricated zero-bandwidth message or a reserved maximum buffer.
            return std::max(size_t{1}, static_cast<size_t>(std::ceil(bytes)));
        }

        /** @return Whether this phase executes the primary sharded dense view. */
        bool denseSharded(const DevicePlanConfig &device, PlanningMainForwardPhase phase)
        {
            return device.total_shards > 1 && !(phase == PlanningMainForwardPhase::Decode &&
                std::find(device.additional_weight_sets.begin(), device.additional_weight_sets.end(),
                    AdditionalPersistentWeightSet::ReplicatedDenseDecode) != device.additional_weight_sets.end());
        }

        /** @return Exact Hypergeometric(E, n, K) CDF P(X < m) computed stably in log-space. */
        double hypergeomCdfLess(int E, int n, int K, int m) noexcept
        {
            if (m <= 0) return 0.0;
            if (m > K || m > n) return 1.0;
            const int upper = std::min({m - 1, K, n});
            const int lower = std::max(0, K - (E - n));
            if (upper < lower) return 0.0;
            const double log_denom = std::lgamma(E + 1.0) - std::lgamma(K + 1.0) - std::lgamma(E - K + 1.0);
            double sum = 0.0;
            for (int k = lower; k <= upper; ++k)
            {
                const double log_p =
                    (std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0)) +
                    (std::lgamma(E - n + 1.0) - std::lgamma(K - k + 1.0) - std::lgamma(E - n - (K - k) + 1.0)) -
                    log_denom;
                sum += std::exp(log_p);
            }
            return std::clamp(sum, 0.0, 1.0);
        }

        /** @return Exact Binomial(n, p) CDF P(X < m) computed stably in log-space. */
        double binomCdfLess(int n, double p, int m) noexcept
        {
            if (m <= 0) return 0.0;
            if (m > n) return 1.0;
            if (p <= 0.0) return 1.0;
            if (p >= 1.0) return 0.0;
            const double log_p = std::log(p);
            const double log_q = std::log1p(-p);
            const double lg_n = std::lgamma(n + 1.0);
            double sum = 0.0;
            for (int k = 0; k < m; ++k)
            {
                const double log_term = lg_n - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0) +
                    k * log_p + (n - k) * log_q;
                sum += std::exp(log_term);
            }
            return std::clamp(sum, 0.0, 1.0);
        }
    }

    PlanningExpertWorkExpectation planningApportionedTierMaxExpectation(
        int model_experts, int top_k,
        std::span<const int> owner_expert_counts, size_t token_rows)
    {
        if (model_experts <= 0 || top_k <= 0 || top_k > model_experts)
            throw std::invalid_argument("Apportioned tier expectation requires valid router population and top-k");
        if (token_rows == 0 || owner_expert_counts.empty()) return {0.0, 0.0};
        std::vector<int> active;
        active.reserve(owner_expert_counts.size());
        int max_owned = 0;
        for (const int count : owner_expert_counts)
        {
            if (count < 0 || count > model_experts)
                throw std::invalid_argument("Apportioned owner expert count is outside [0, E]");
            if (count > 0)
            {
                active.push_back(count);
                max_owned = std::max(max_owned, count);
            }
        }
        if (active.empty()) return {0.0, 0.0};
        const auto single_max = PlanningExpertExecutionShare(PlanningExpertExecution::OwnedExperts, max_owned)
            .uniformExpectation(model_experts, top_k, token_rows);
        if (active.size() == 1u) return single_max;

        const double E = static_cast<double>(model_experts);
        const double K = static_cast<double>(top_k);
        const double M = static_cast<double>(token_rows);
        const double total_trials = M * K;
        double emax_rows = 0.0;
        if (token_rows == 1u)
        {
            // Exact per-token hypergeometric marginals; negative association
            // guarantees sum_{m=1..K} (1 - prod_i P(X_i < m)) <= E[max_i X_i].
            for (int m = 1; m <= top_k; ++m)
            {
                double prod = 1.0;
                for (const int ni : active) prod *= hypergeomCdfLess(model_experts, ni, top_k, m);
                const double p_ge = 1.0 - prod;
                if (p_ge <= 0.0) break;
                emax_rows += p_ge;
            }
            emax_rows = std::max(single_max.routed_rows, std::min(K, emax_rows));
            return {emax_rows, std::min(static_cast<double>(max_owned), emax_rows)};
        }
        if (total_trials <= 128.0)
        {
            const int n_trials = static_cast<int>(token_rows * static_cast<size_t>(top_k));
            for (int m = 1; m <= n_trials; ++m)
            {
                double prod = 1.0;
                for (const int ni : active) prod *= binomCdfLess(n_trials, static_cast<double>(ni) / E, m);
                const double p_ge = 1.0 - prod;
                if (p_ge < 1e-12) break;
                emax_rows += p_ge;
            }
        }
        else
        {
            // Deterministic 64-point Normal-CDF tail integral using exact per-token
            // hypergeometric variance across M independent tokens.
            constexpr int kSteps = 64;
            const double fpc = model_experts > 1 ? (E - K) / (E - 1.0) : 0.0;
            std::vector<double> mus(active.size()), sigs(active.size());
            double max_mu = 0.0, max_sig = 0.0;
            for (size_t i = 0; i < active.size(); ++i)
            {
                const double p = static_cast<double>(active[i]) / E;
                mus[i] = total_trials * p;
                sigs[i] = std::sqrt(std::max(1e-12, total_trials * p * (1.0 - p) * fpc));
                max_mu = std::max(max_mu, mus[i]);
                max_sig = std::max(max_sig, sigs[i]);
            }
            const double lo = std::max(0.0, max_mu - 6.0 * max_sig);
            const double hi = std::min(total_trials, max_mu + 6.0 * max_sig);
            if (hi <= lo) emax_rows = max_mu;
            else
            {
                const double dx = (hi - lo) / kSteps;
                const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
                double acc = lo;
                for (int s = 0; s < kSteps; ++s)
                {
                    const double x = lo + (s + 0.5) * dx;
                    double prod = 1.0;
                    for (size_t i = 0; i < active.size(); ++i)
                        prod *= 0.5 * (1.0 + std::erf((x - mus[i]) / sigs[i] * inv_sqrt2));
                    acc += (1.0 - prod) * dx;
                }
                emax_rows = acc;
            }
        }
        emax_rows = std::max(single_max.routed_rows, std::min(total_trials, emax_rows));
        const double distinct = max_owned == 1
            ? std::min(1.0, emax_rows)
            : -static_cast<double>(max_owned) * std::expm1(emax_rows * std::log1p(-1.0 / static_cast<double>(max_owned)));
        const double emax_nonempty = std::clamp(distinct, single_max.nonempty_experts,
            std::min(static_cast<double>(max_owned), emax_rows));
        return {emax_rows, emax_nonempty};
    }

    double planningMTPDraftHopsPerToken(const MTPRuntimeConfig &mtp) noexcept
    {
        if (!mtp.enabled) return 0.0;
        if (mtp.depth_policy.mode == MTPDepthPolicyMode::Fixed)
            return static_cast<double>(std::max(1, mtp.draft_tokens));
        if (mtp.depth_policy.initial_depth > 0)
            return static_cast<double>(mtp.depth_policy.initial_depth);
        const int lo = std::max(1, mtp.depth_policy.min_depth);
        const int hi = std::max(lo, resolveMTPMaximumExecutionDraftDepth(mtp));
        return std::sqrt(static_cast<double>(lo) * static_cast<double>(hi));
    }

    double planningStripedHostTransferSeconds(
        double d2h_seconds, double h2d_seconds, int stripes, double per_stripe_overhead_seconds)
    {
        if (!std::isfinite(d2h_seconds) || d2h_seconds < 0.0 ||
            !std::isfinite(h2d_seconds) || h2d_seconds < 0.0 ||
            !std::isfinite(per_stripe_overhead_seconds) || per_stripe_overhead_seconds < 0.0 ||
            stripes < 1)
            throw std::invalid_argument("Striped host transfer requires non-negative legs/overhead and stripes >= 1");
        if (stripes == 1)
            return d2h_seconds + h2d_seconds;
        return std::max(d2h_seconds, h2d_seconds) +
               std::min(d2h_seconds, h2d_seconds) / static_cast<double>(stripes) +
               static_cast<double>(stripes) * per_stripe_overhead_seconds;
    }

    double planningSharedSocketDDRFloorSeconds(
        double cpu_seconds, double pcie_seconds,
        double cpu_memory_bytes, double host_dma_bytes,
        double socket_ddr_bytes_per_second)
    {
        if (!std::isfinite(cpu_seconds) || cpu_seconds < 0.0 ||
            !std::isfinite(pcie_seconds) || pcie_seconds < 0.0 ||
            !std::isfinite(cpu_memory_bytes) || cpu_memory_bytes < 0.0 ||
            !std::isfinite(host_dma_bytes) || host_dma_bytes < 0.0 ||
            !std::isfinite(socket_ddr_bytes_per_second) || socket_ddr_bytes_per_second <= 0.0)
            throw std::invalid_argument("Shared socket DDR floor requires non-negative times/bytes and positive DDR bandwidth");
        const double ddr_floor = (cpu_memory_bytes + host_dma_bytes) / socket_ddr_bytes_per_second;
        return std::max({cpu_seconds, pcie_seconds, ddr_floor});
    }

    std::vector<double> planningCappedZipfPrior(int expert_count, int top_k, double zipf_s)
    {
        if (expert_count <= 0 || top_k <= 0 || top_k > expert_count || !std::isfinite(zipf_s) || zipf_s < 0.0)
            throw std::invalid_argument("Capped Zipf prior requires valid E > 0, 1 <= top_k <= E, and s >= 0");
        std::vector<double> weights(static_cast<std::size_t>(expert_count), 1.0);
        if (zipf_s > 0.0)
        {
            for (int r = 0; r < expert_count; ++r)
                weights[static_cast<std::size_t>(r)] = std::pow(static_cast<double>(r + 1), -zipf_s);
        }
        const double cap = 1.0 / static_cast<double>(top_k);
        std::vector<double> probs(static_cast<std::size_t>(expert_count), 0.0);
        std::vector<bool> capped(static_cast<std::size_t>(expert_count), false);
        double remaining_mass = 1.0;
        while (true)
        {
            double active_weight = 0.0;
            for (int i = 0; i < expert_count; ++i)
                if (!capped[static_cast<std::size_t>(i)])
                    active_weight += weights[static_cast<std::size_t>(i)];
            if (active_weight <= 0.0) break;
            bool newly_capped = false;
            for (int i = 0; i < expert_count; ++i)
            {
                if (capped[static_cast<std::size_t>(i)]) continue;
                const double p = remaining_mass * (weights[static_cast<std::size_t>(i)] / active_weight);
                if (p > cap + 1e-15)
                {
                    probs[static_cast<std::size_t>(i)] = cap;
                    capped[static_cast<std::size_t>(i)] = true;
                    remaining_mass -= cap;
                    newly_capped = true;
                }
                else
                {
                    probs[static_cast<std::size_t>(i)] = p;
                }
            }
            if (!newly_capped) break;
        }
        double total = 0.0;
        for (const double p : probs) total += p;
        if (total > 0.0)
            for (double &p : probs) p /= total;
        return probs;
    }

    PlanningExpertWorkExpectation planningSkewedTierExpectation(
        int expert_count, int top_k,
        std::span<const double> slot_probabilities,
        std::span<const int> owned_expert_ids,
        size_t token_rows)
    {
        if (expert_count <= 0 || top_k <= 0 || top_k > expert_count ||
            static_cast<int>(slot_probabilities.size()) != expert_count)
            throw std::invalid_argument("Skewed tier expectation requires valid E, top_k, and full slot probability vector");
        if (token_rows == 0 || owned_expert_ids.empty()) return {0.0, 0.0};
        double hit_mass = 0.0;
        double expected_nonempty = 0.0;
        const double K = static_cast<double>(top_k);
        const double M = static_cast<double>(token_rows);
        for (const int id : owned_expert_ids)
        {
            if (id < 0 || id >= expert_count)
                throw std::invalid_argument("Owned expert ID out of [0, E) range");
            const double p = slot_probabilities[static_cast<std::size_t>(id)];
            if (!std::isfinite(p) || p < 0.0)
                throw std::invalid_argument("Slot probability must be finite and non-negative");
            hit_mass += p;
            const double inc = std::clamp(K * p, 0.0, 1.0);
            expected_nonempty += (inc >= 1.0) ? 1.0 : -std::expm1(M * std::log1p(-inc));
        }
        const double routed_rows = std::clamp(hit_mass, 0.0, 1.0) * K * M;
        const double nonempty = std::min({static_cast<double>(owned_expert_ids.size()), routed_rows, expected_nonempty});
        return {routed_rows, nonempty};
    }

    PlanningLptPartitionResult planningLptExpertPartition(
        std::span<const double> expert_masses, int participant_count)
    {
        if (participant_count <= 0)
            throw std::invalid_argument("LPT expert partition requires participant_count > 0");
        const std::size_t m = static_cast<std::size_t>(participant_count);
        PlanningLptPartitionResult res;
        res.participant_experts.resize(m);
        res.participant_masses.assign(m, 0.0);
        std::vector<int> order(expert_masses.size());
        for (std::size_t i = 0; i < expert_masses.size(); ++i)
        {
            if (!std::isfinite(expert_masses[i]) || expert_masses[i] < 0.0)
                throw std::invalid_argument("LPT expert mass must be finite and non-negative");
            order[i] = static_cast<int>(i);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return expert_masses[static_cast<std::size_t>(a)] > expert_masses[static_cast<std::size_t>(b)];
        });
        double total_mass = 0.0;
        for (const int id : order)
        {
            const double mass = expert_masses[static_cast<std::size_t>(id)];
            total_mass += mass;
            std::size_t lightest = 0;
            for (std::size_t p = 1; p < m; ++p)
                if (res.participant_masses[p] < res.participant_masses[lightest])
                    lightest = p;
            res.participant_experts[lightest].push_back(id);
            res.participant_masses[lightest] += mass;
        }
        const double mean = total_mass / static_cast<double>(m);
        double peak = 0.0;
        for (const double q : res.participant_masses) peak = std::max(peak, q);
        res.peak_to_mean_imbalance = (mean > 0.0) ? (peak / mean) : 1.0;
        return res;
    }

    PlanningMTPAcceptanceProfile PlanningMTPAcceptanceProfile::geometric(double conditional_rate, int max_depth)
    {
        if (!std::isfinite(conditional_rate) || conditional_rate < 0.0 || conditional_rate > 1.0 || max_depth < 0)
            throw std::invalid_argument("Geometric MTP acceptance requires 0 <= r <= 1 and max_depth >= 0");
        PlanningMTPAcceptanceProfile profile;
        profile.survival_probabilities.reserve(static_cast<std::size_t>(max_depth));
        double cur = 1.0;
        for (int j = 1; j <= max_depth; ++j)
        {
            cur *= conditional_rate;
            profile.survival_probabilities.push_back(cur);
        }
        return profile;
    }

    double PlanningMTPAcceptanceProfile::expectedEmissions(int draft_depth) const
    {
        if (draft_depth < 0)
            throw std::invalid_argument("MTP draft depth must be non-negative");
        if (draft_depth == 0) return 1.0;
        if (static_cast<int>(survival_probabilities.size()) < draft_depth)
            throw std::invalid_argument("MTP acceptance profile does not cover requested draft depth");
        double prev = 1.0;
        double emitted = 1.0;
        for (int j = 0; j < draft_depth; ++j)
        {
            const double a = survival_probabilities[static_cast<std::size_t>(j)];
            if (!std::isfinite(a) || a < 0.0 || a > prev + 1e-12)
                throw std::invalid_argument("MTP survival probabilities must satisfy 1 >= alpha_1 >= ... >= alpha_D >= 0");
            const double clamped = std::min(a, prev);
            emitted += clamped;
            prev = clamped;
        }
        return emitted;
    }

    double planningEffectiveMTPSecondsPerToken(
        double verify_batch_seconds, int draft_depth, double draft_hop_seconds,
        const PlanningMTPAcceptanceProfile &acceptance)
    {
        if (!std::isfinite(verify_batch_seconds) || verify_batch_seconds <= 0.0 ||
            draft_depth < 0 || !std::isfinite(draft_hop_seconds) || draft_hop_seconds < 0.0)
            throw std::invalid_argument("Effective MTP cost requires positive verify time and non-negative depth/draft time");
        const double E_D = acceptance.expectedEmissions(draft_depth);
        return (verify_batch_seconds + static_cast<double>(draft_depth) * draft_hop_seconds) / E_D;
    }

    struct PlanningRequestCostModel::InvocationCost
    {
        double compute = 0;
        double communication = 0;
        double ssd_expert_io = 0;             ///< Steady-state CPU SSD routed-expert miss I/O seconds.
        std::vector<double> stage_seconds;    ///< Per-pipeline-stage compute + intra-stage communication + SSD I/O.
        std::vector<double> boundary_seconds; ///< Inter-stage PP trunk exchanges (size = max(0, K - 1)).
        std::set<std::string> qualifications;

        /** @return Dependent compute, communication, and SSD expert I/O; no speculative overlap credit. */
        double seconds() const { return planningSerialSeconds(std::array{compute, communication, ssd_expert_io}); }

        /** @return Exact synchronous O(K) chunk-pipelined prefill makespan across K >= 1 stages. */
        static double pipelinedPrefillSeconds(
            const InvocationCost &full_chunk,
            int complete,
            const InvocationCost *tail_chunk,
            double *out_bottleneck = nullptr)
        {
            const std::size_t k = full_chunk.stage_seconds.size();
            if (k <= 1u || full_chunk.boundary_seconds.size() + 1u != k)
            {
                if (out_bottleneck)
                    *out_bottleneck = full_chunk.seconds();
                return full_chunk.seconds() * static_cast<double>(complete) +
                       (tail_chunk ? tail_chunk->seconds() : 0.0);
            }
            if (complete <= 0)
            {
                if (out_bottleneck)
                    *out_bottleneck = 0.0;
                return tail_chunk ? tail_chunk->seconds() : 0.0;
            }
            double bottleneck = 0.0;
            for (const double s : full_chunk.stage_seconds)
                bottleneck = std::max(bottleneck, s);
            for (const double h : full_chunk.boundary_seconds)
                bottleneck = std::max(bottleneck, h);
            if (out_bottleneck)
                *out_bottleneck = bottleneck;

            std::vector<double> finish(k, 0.0);
            double prefix = 0.0;
            for (std::size_t s = 0; s < k; ++s)
            {
                if (s > 0u)
                    prefix += full_chunk.boundary_seconds[s - 1u];
                prefix += full_chunk.stage_seconds[s];
                finish[s] = static_cast<double>(complete - 1) * bottleneck + prefix;
            }
            if (!tail_chunk)
                return finish.back();
            if (tail_chunk->stage_seconds.size() != k ||
                tail_chunk->boundary_seconds.size() + 1u != k)
            {
                return finish.back() + tail_chunk->seconds();
            }
            double t = finish[0] + tail_chunk->stage_seconds[0];
            for (std::size_t s = 1; s < k; ++s)
            {
                t = std::max(finish[s], t + tail_chunk->boundary_seconds[s - 1u]) +
                    tail_chunk->stage_seconds[s];
            }
            return t;
        }
    };

    std::optional<AutomaticOrchestrationPlanner::Evaluate> PlanningRequestCostModel::prepare(
        const AutomaticPlanningPreparation &context)
    {
        auto phase_begin = std::chrono::steady_clock::now();
        // Include preparation, publication and resource retirement in each
        // evidence family. Native sample intervals alone hide startup costs.
        const auto completed_phase = [&](const char *name) {
            const auto now = std::chrono::steady_clock::now();
            LOG_INFO("[PlanningEvidenceWall] discovery_rank=" << (context.mpi() ? context.mpi()->rank() : 0)
                << " phase=" << name << " seconds="
                << std::chrono::duration<double>(now - phase_begin).count());
            phase_begin = now;
        };
        auto weights = PlanningWeightServiceModel::collect(context);
        completed_phase("weights_and_streaming");
        std::optional<AutomaticOrchestrationRequest> request;
        acceptPlanningCostPreparation(context.mpi(), [&] {
            request = std::get<AutomaticOrchestrationRequest>(resolveOrchestrationIntent(context.request()));
        });
        auto arithmetic = PlanningKernelServiceCatalog::collect(context.mpi(), context.inventory(), *request,
            PlanningFP32ArithmeticPlan{});
        completed_phase("fp32_arithmetic");
        // This is a bounded FP32 link-service basis, not a precision override
        // for inference. The final evidence labels volume proxies explicitly.
        constexpr std::array precisions{PlanningAllreducePrecision::FP32};
        const auto &profile = context.metadata().memoryProfile();
        const bool has_immutable_row_table = std::any_of(
            profile.tensors.begin(), profile.tensors.end(),
            [](const auto &t) { return inferWeightRole(t.name) == WeightRole::ImmutableRowTable; });
        const auto host_table_scope = has_immutable_row_table
            ? PlanningHostTableScope::RankLocalImmutableTable
            : PlanningHostTableScope::None;
        auto communication = PlanningCommunicationService::collect(context.mpi(), context.inventory(), *request,
            profile.d_model, 64, precisions,
            context.request().routed_expert_compute_policy,
            PlanningLocalTPMeasurementMode::NativeCollective,
            host_table_scope);
        completed_phase("communication");
        if (!context.isRoot()) return std::nullopt;
        auto service = std::make_shared<const PlanningRequestCostModel>(context.metadata(), context.inventory(),
            std::move(*weights), std::move(*arithmetic), PlanningCommunicationCost(context.inventory(),
                communication->native(), communication->mpi(), communication->hostDevice()));
        // The closure owns immutable evidence. It borrows neither the root
        // GGUF reader nor the preparation stack and retains no GPU resources.
        return [service](const auto &candidate, const auto &workload) { return service->evaluate(candidate, workload); };
    }

    PlanningRequestCostModel::PlanningRequestCostModel(PlanningModelMetadata model, ClusterInventory inventory,
        PlanningWeightServiceModel weights, PlanningKernelServiceCatalog arithmetic,
        PlanningCommunicationCost communication)
        : model_(std::move(model)), inventory_(std::move(inventory)), weights_(std::move(weights)),
          arithmetic_(std::move(arithmetic)), communication_(std::move(communication))
    {
        const auto &memory = weights_.streamingEvidence();
        if (!std::holds_alternative<PlanningFP32ArithmeticPlan>(arithmetic_.source()) ||
            arithmetic_.records().size() != memory.records().size())
            throw std::invalid_argument("Request cost requires a complete dedicated FP32 arithmetic basis");
        for (const auto &record : memory.records())
        {
            const auto &observer = record.observer;
            const auto &compute = arithmetic_.serviceFor(observer.discoveryRank(), observer.device());
            if (compute.observer != observer)
                throw std::invalid_argument("Request cost arithmetic and streaming observations have different physical owners");
            const auto &fp32 = std::get<PlanningFP32ArithmeticObservations>(compute.observation);
            const auto &stream = std::get<PlanningMemoryBandwidthObservation>(record.observation);
            if (observer.device().is_cpu() && (!fp32.cpu || fp32.cpu->workers != stream.request.workers() ||
                    fp32.cpu->execution != stream.request.cpuGeometry()))
                throw std::invalid_argument("Request cost arithmetic and streaming observations have different CPU workshares");
        }
        prepareComputeCohorts();
        for (const auto &tensor : model_.memoryProfile().tensors)
        {
            if (!tensor.elements || !tensor.native_bytes ||
                !source_bytes_per_element_.emplace(tensor.name, double(tensor.native_bytes) / tensor.elements).second)
                throw std::invalid_argument("Request cost requires a complete unique native tensor inventory");
        }
    }

    void PlanningRequestCostModel::prepareComputeCohorts()
    {
        // PCI location and measured speed are deliberately absent: they remain
        // physical-link evidence, not compute-class identity. Unknown required
        // hardware fields never authorize pooling with another unknown device.
        using Class=std::tuple<int,int,int,DeviceType,std::string,std::string,int,int,int,size_t,size_t,float,float,float>;
        std::map<Class,std::vector<const PlanningServiceObserver*>> classes;
        for(const auto &record:weights_.streamingEvidence().records()) {
            const auto &observer=record.observer;const auto device=observer.device();
            if(!device.is_gpu())continue;
            compute_cohorts_[{observer.discoveryRank(),device}]={device};
            const auto rank=std::find_if(inventory_.ranks.begin(),inventory_.ranks.end(),
                [&](const auto &r){return r.rank==observer.discoveryRank();});
            if(rank==inventory_.ranks.end() || rank->node_id!=observer.physicalNode())
                throw std::invalid_argument("Compute class lost its original discovery owner");
            const auto found=std::find_if(rank->gpus.begin(),rank->gpus.end(),[&](const auto &g){
                return g.type==device.type && g.local_device_id==device.ordinal;});
            if(found==rank->gpus.end() || found->uuid!=observer.uuid() || found->numa_node!=observer.numaNode())
                throw std::invalid_argument("Compute class differs from authenticated physical observer");
            const auto &g=*found;
            const bool isa=device.is_cuda() ? g.compute_capability_major>0 && g.compute_capability_minor>=0 :
                device.is_rocm() && !g.native_isa.empty();
            if(!isa || g.name.empty() || g.uuid.empty() || g.numa_node<0 || g.compute_units<=0 ||
               !g.memory_bytes || !g.last_level_cache_bytes ||
               !std::isfinite(g.tflops_fp16) || !std::isfinite(g.tflops_int8) || !std::isfinite(g.memory_bandwidth_gbps) ||
               g.tflops_fp16<0 || g.tflops_int8<0 || g.memory_bandwidth_gbps<0)continue;
            classes[{observer.discoveryRank(),observer.physicalNode(),observer.numaNode(),device.type,g.name,g.native_isa,
                g.compute_units,g.compute_capability_major,g.compute_capability_minor,g.memory_bytes,g.last_level_cache_bytes,
                g.tflops_fp16,g.tflops_int8,g.memory_bandwidth_gbps}].push_back(&observer);
        }
        std::ostringstream evidence;
        for(const auto &[key,members]:classes) {
            if(members.size()<2)continue;
            std::vector<DeviceId> devices;devices.reserve(members.size());
            for(const auto *member:members)devices.push_back(member->device());
            evidence << "; original-rank=" << members.front()->discoveryRank()
                << "/node=" << members.front()->physicalNode() << "/NUMA=" << members.front()->numaNode() << " UUIDs=[";
            bool first=true;
            for(const auto *member:members) {
                compute_cohorts_.at({member->discoveryRank(),member->device()})=devices;
                if(!first)evidence << ',';
                first=false;evidence << member->uuid();
            }
            evidence << ']';
        }
        if(!evidence.str().empty())compute_cohort_evidence_=
            "same-class GPU median complete compute predictions over original per-endpoint receipts; "
            "same source family/precision/local geometry; physical admission and links unpooled; CPU exact"+evidence.str();
    }

    double PlanningRequestCostModel::medianSeconds(int rank,DeviceId device,
        const std::function<double(int,DeviceId)> &estimate) const
    {
        if(!device.is_gpu())return estimate(rank,device);
        // Catalog aliases authenticate physical identity. Resolve the original
        // measured owner before choosing its class or interpreting any ordinal.
        const auto &observer=weights_.streamingEvidence().serviceFor(rank,device).observer;
        const int observed_rank=observer.discoveryRank();
        const auto found=compute_cohorts_.find({observed_rank,observer.device()});
        if(found==compute_cohorts_.end())throw std::invalid_argument("No authenticated GPU compute cohort");
        if(found->second.size()==1)return estimate(observed_rank,observer.device());
        std::vector<double> seconds;seconds.reserve(found->second.size());
        for(const auto member:found->second) {
            const auto value=estimate(observed_rank,member);
            if(!std::isfinite(value) || value<0)throw std::invalid_argument("Invalid same-class compute prediction");
            seconds.push_back(value);
        }
        std::sort(seconds.begin(),seconds.end());
        const auto middle=seconds.size()/2;
        return seconds.size()%2 ? seconds[middle] : seconds[middle-1]+(seconds[middle]-seconds[middle-1])/2;
    }

    double PlanningRequestCostModel::parameterBytes(const PlanningWeightOperand &weight) const
    {
        const auto found = source_bytes_per_element_.find(weight.source_name);
        if (found == source_bytes_per_element_.end())
            throw std::invalid_argument("Request operand does not belong to its measured model");
        return weight.geometry.elements() * (weight.representation == ModelPreparedWeightRepresentation::FP32
            ? sizeof(float) : weight.representation == ModelPreparedWeightRepresentation::FP16
                ? sizeof(uint16_t) : found->second);
    }

    double PlanningRequestCostModel::scalarSeconds(int rank, DeviceId device, int rows,
        double operations, double bytes) const
    {
        return medianSeconds(rank,device,[&](int observed_rank,DeviceId observed) {
            const auto &observation=std::get<PlanningFP32ArithmeticObservations>(arithmetic_.serviceFor(observed_rank,observed).observation);
            const auto &decode=observation.phases.at(0);const auto &prefill=observation.phases.at(1);
            constexpr double kFP32BasisOps =
                2.0 * static_cast<double>(PlanningFP32ArithmeticPlan::kN) *
                static_cast<double>(PlanningFP32ArithmeticPlan::kK);
            const double effective_rows =
                prefill.service.unitsPerSecond() > decode.service.unitsPerSecond()
                    ? std::max(static_cast<double>(rows), operations / kFP32BasisOps)
                    : static_cast<double>(rows);
            return std::max(planningArithmeticSeconds(decode.service,prefill.rows,prefill.service,effective_rows,operations),
                weights_.memorySeconds(observed_rank,observed,bytes));
        });
    }

    PlanningRequestCostModel::InvocationCost PlanningRequestCostModel::invocation(
        const AdmittedOrchestrationCandidate &candidate, PlanningMainForwardPhase phase, int rows, double context,
        const PlanningRoutingCalibration *calibration, int concurrent_seats) const
    {
        concurrent_seats = std::max(1, concurrent_seats);
        const auto work = compilePlanningForwardWeightWork(model_, candidate, phase);
        const auto &devices = candidate.devicePlans();
        if (work.size() != devices.size()) throw std::logic_error("Request work lost compiled participant identity");
        const auto &profile = model_.memoryProfile();
        const int layers = model_.mainLayerCount();
        const bool use_skewed_prior = calibration &&
            !calibration->expert_slot_probabilities.empty() &&
            static_cast<int>(calibration->expert_slot_probabilities.size()) == profile.expert_count;
        const int staging_stripes = calibration ? std::max(1, calibration->host_staging_stripes) : 1;
        const double stripe_overhead = calibration ? std::max(0.0, calibration->per_stripe_overhead_seconds) : 0.0;

        // Precompute per-(layer, tier_index) logical expert slices by execution policy (Track 86):
        // - OwnedExperts partitions distinct experts across participants in that tier (sum quotas).
        // - ReplicatedExperts / BalancedReplicaAssignment share the same logical quota across
        //   every cohort participant (take max, never sum across replicas/shards).
        struct TierSlice
        {
            int prefix_offset = 0;
            int logical_experts = 0;
        };
        std::vector<std::map<int, TierSlice>> layer_tier_slices(static_cast<std::size_t>(std::max(0, layers)));
        if (use_skewed_prior)
        {
            struct TierAccum
            {
                int owned_sum = 0;
                int shared_max = 0;
            };
            std::vector<std::map<int, TierAccum>> accum(static_cast<std::size_t>(std::max(0, layers)));
            for (const auto &p : work)
            {
                for (const auto &e : p.routed)
                {
                    if (e.layer < 0 || e.layer >= layers) continue;
                    auto &layer_map = accum[static_cast<std::size_t>(e.layer)];
                    for (const auto &sh : e.execution_shares)
                    {
                        if (sh.experts() <= 0) continue;
                        auto &entry = layer_map[sh.tierIndex()];
                        if (sh.execution() == PlanningExpertExecution::OwnedExperts)
                            entry.owned_sum += sh.experts();
                        else
                            entry.shared_max = std::max(entry.shared_max, sh.experts());
                    }
                }
            }
            for (int l = 0; l < layers; ++l)
            {
                int running_prefix = 0;
                auto &slices = layer_tier_slices[static_cast<std::size_t>(l)];
                for (const auto &[tier_idx, tc] : accum[static_cast<std::size_t>(l)])
                {
                    const int raw_logical = tc.owned_sum + tc.shared_max;
                    const int clamped = std::clamp(raw_logical, 0, std::max(0, profile.expert_count - running_prefix));
                    slices[tier_idx] = {running_prefix, clamped};
                    running_prefix += clamped;
                }
            }
        }

        // Shared Track 86 per-layer route expectation across compute and overlay traffic.
        const auto routedExpectation = [&](const PlanningRoutedExpertWeightWork &expert, size_t token_rows)
            -> PlanningExpertWorkExpectation
        {
            if (!use_skewed_prior || expert.execution_shares.empty() ||
                expert.layer < 0 || expert.layer >= layers)
                return expert.uniformExpectation(token_rows);
            const auto &slices = layer_tier_slices[static_cast<std::size_t>(expert.layer)];
            const int E = expert.expert_count;
            PlanningExpertWorkExpectation total{0.0, 0.0};
            for (const auto &share : expert.execution_shares)
            {
                if (share.experts() <= 0) continue;
                const auto it = slices.find(share.tierIndex());
                if (it == slices.end() || it->second.logical_experts <= 0) continue;
                const int start_id = std::clamp(it->second.prefix_offset, 0, E);
                const int tier_len = std::clamp(it->second.logical_experts, 0, E - start_id);
                if (tier_len <= 0) continue;
                std::vector<int> tier_ids;
                tier_ids.reserve(static_cast<std::size_t>(tier_len));
                for (int id = start_id; id < start_id + tier_len; ++id)
                    tier_ids.push_back(id);
                const auto tier_exp = planningSkewedTierExpectation(
                    E, expert.routes_per_token, calibration->expert_slot_probabilities, tier_ids, token_rows);
                double scale = 1.0;
                if (share.execution() == PlanningExpertExecution::OwnedExperts)
                    scale = static_cast<double>(share.experts()) / static_cast<double>(tier_len);
                else if (share.execution() == PlanningExpertExecution::BalancedReplicaAssignment)
                    scale = 1.0 / static_cast<double>(std::max(1, share.assignmentParticipants()));
                // ReplicatedExperts executes every route in its tier (scale == 1.0).
                total.routed_rows += tier_exp.routed_rows * scale;
                const double cap = share.execution() == PlanningExpertExecution::OwnedExperts
                    ? static_cast<double>(share.experts())
                    : static_cast<double>(share.experts()) /
                          static_cast<double>(std::max(1, share.assignmentParticipants()));
                total.nonempty_experts += std::min(cap, tier_exp.nonempty_experts * scale);
            }
            return total;
        };
        InvocationCost result;
        if (use_skewed_prior)
            result.qualifications.insert("same-format shape extrapolation; skew-calibrated MoE routing prior shared across compute and overlay traffic");
        else
            result.qualifications.insert("same-format shape extrapolation; uniform distinct top-k; no future migration benefit");
        if(!compute_cohort_evidence_.empty())result.qualifications.insert(compute_cohort_evidence_);
        result.qualifications.insert("FP32 scalar/attention/GDN roofline proxies with ideal invocation-local state reuse");
        result.qualifications.insert("coarse layer joins; dependent layers and communications; no transfer/compute overlap credit");

        /** @brief Candidate-local arithmetic only; no physical byte reservations or live accounting. */
        struct ParticipantCost
        {
            double entry = 0, terminal = 0;
            std::vector<double> ordinary, experts, ssd_io;
            std::vector<const PlanningRoutedExpertWeightWork *> routed;
        };
        std::vector<ParticipantCost> local(work.size());
        for (size_t index = 0; index < work.size(); ++index)
        {
            const auto &participant = work[index];
            if (participant.execution_rank != devices[index].world_rank || participant.device != devices[index].device)
                throw std::logic_error("Request work and compiled device order disagree");
            auto &cost = local[index];
            cost.ordinary.resize(layers);
            cost.experts.resize(layers);
            cost.ssd_io.resize(layers);
            cost.routed.resize(layers);
            // Group same-format GPU layer projections so persistent per-layer
            // megakernels pay one launch amortization per format rather than
            // repeating standalone single-matrix launch latency on every tensor.
            using FusedProjectionKey = std::tuple<int, std::string, FloatingActivationOperandPrecision, int>;
            struct FusedProjectionVolume { double elements = 0; double activation_width_sum = 0; };
            std::map<FusedProjectionKey, FusedProjectionVolume> fused_gpu_projections;

            for (const auto &operation : participant.ordinary)
                std::visit([&](const auto &value) {
                    using Operation = std::decay_t<decltype(value)>;
                    const auto &weight = value.weight;
                    const int count = planningWeightInvocationRows(weight.role, rows, weight.source_name);
                    const bool terminal = planningTerminalWeight(weight.role, weight.layer, weight.source_name);
                    double seconds = 0;
                    if constexpr (std::is_same_v<Operation, PlanningUnclassifiedWeight>)
                        throw std::invalid_argument("Unclassified request work: " + weight.source_name);
                    else if constexpr (std::is_same_v<Operation, PlanningProjectionWeight> ||
                                       std::is_same_v<Operation, PlanningRouterWeight>)
                    {
                        const auto &shape = *weight.geometry.matrix();
                        const bool fused_layer_gpu = participant.device.is_gpu() &&
                            weight.layer >= 0 && weight.layer < layers &&
                            !terminal &&
                            weight.role != WeightRole::Embedding;
                        if (fused_layer_gpu)
                        {
                            auto &vol = fused_gpu_projections[{weight.layer, std::string(weight.executionFormat()),
                                weight.operand_precision, count}];
                            vol.elements += static_cast<double>(shape.rows) * shape.columns;
                            vol.activation_width_sum += static_cast<double>(shape.rows + shape.columns);
                        }
                        else
                        {
                            seconds = medianSeconds(participant.discovery_rank,participant.device,[&](int observed_rank,DeviceId observed) {
                                return weights_.projectionSeconds(observed_rank,observed,weight,count);
                            });
                        }
                        if constexpr (std::is_same_v<Operation, PlanningRouterWeight>)
                        {
                            result.qualifications.insert("router uses same-format projection plus FP32 top-k work proxy");
                            seconds += scalarSeconds(participant.discovery_rank, participant.device, count,
                                double(count) * shape.rows * (5 + profile.expert_used_count),
                                sizeof(float) * double(count) * (shape.rows + 2 * profile.expert_used_count));
                        }
                        if (weight.role == WeightRole::FFNGate || weight.role == WeightRole::SharedExpertGate)
                            seconds += scalarSeconds(participant.discovery_rank, participant.device, count,
                                6.0 * count * shape.rows, 3.0 * sizeof(float) * count * shape.rows);
                        if (weight.role == WeightRole::LMHead)
                            seconds += scalarSeconds(participant.discovery_rank, participant.device, count,
                                5.0 * count * profile.vocab_size, 3.0 * sizeof(float) * count * profile.vocab_size);
                    }
                    else if constexpr (std::is_same_v<Operation, PlanningEmbeddingWeight>)
                    {
                        const auto &shape = weight.geometry.matrix();
                        if (!shape || !shape->rows) throw std::invalid_argument("Embedding work lacks its table geometry");
                        // One indexed row per token, never the entire table.
                        // A vocabulary-sharded participant sees the uniform
                        // token-share proxy; its collective is priced separately.
                        const double share = double(shape->rows) / profile.vocab_size;
                        seconds = scalarSeconds(participant.discovery_rank, participant.device, count,
                            2.0 * count * shape->columns * share,
                            count * (parameterBytes(weight) / shape->rows * share + sizeof(float) * profile.d_model));
                    }
                    else if (weight.role == WeightRole::DeepSeekV4HashTable)
                    {
                        // Each live token reads its own original top-k integer IDs.
                        seconds = scalarSeconds(participant.discovery_rank, participant.device, count, 0,
                            double(count) * profile.expert_used_count * sizeof(std::int32_t));
                    }
                    else
                    {
                        const double elements = weight.geometry.elements();
                        const bool extension_norm = weight.role == WeightRole::HyperConnectionNorm ||
                            weight.role == WeightRole::SparseIndexerNorm || weight.role == WeightRole::PerLayerEmbeddingNorm;
                        const bool norm = extension_norm || weight.role == WeightRole::Norm || weight.role == WeightRole::OutputNorm;
                        // QSA gains are reused per head; their source extent is
                        // not the transformer's hidden width. HC/PLE gains
                        // already span their full branch or lexical vector.
                        double coordinates = extension_norm ? elements : norm ? std::max(elements, double(profile.d_model)) : elements;
                        if (const auto *qfn = qwen4exp::memoryGeometry(profile);
                            weight.role == WeightRole::SparseIndexerNorm && qfn)
                            coordinates *= weight.source_name.ends_with(".indexer.q_norm.weight")
                                ? qfn->indexer_query_heads : qfn->indexer_key_heads;
                        const double operations = weight.role == WeightRole::GDNSsmParam ? 0 :
                            count * coordinates * (norm ? 8.0 :
                                weight.role == WeightRole::SharedExpertInputGate || weight.role == WeightRole::PerLayerEmbeddingConvolution ? 2.0 : 1.0);
                        seconds = scalarSeconds(participant.discovery_rank, participant.device, count, operations,
                            parameterBytes(weight) + 2.0 * sizeof(float) * count * coordinates);
                    }
                    if (weight.role == WeightRole::Embedding) cost.entry += seconds;
                    else if (terminal) cost.terminal += seconds;
                    else
                    {
                        if (weight.layer < 0 || weight.layer >= layers)
                            throw std::invalid_argument("Ordinary request operation has no main-layer owner");
                        cost.ordinary[weight.layer] += seconds;
                    }
                }, operation);

            for (const auto &[key, vol] : fused_gpu_projections)
            {
                const auto &[layer_idx, fmt, prec, count] = key;
                cost.ordinary[layer_idx] += medianSeconds(participant.discovery_rank, participant.device,
                    [&](int observed_rank, DeviceId observed) {
                        return weights_.projectionVolumeSeconds(observed_rank, observed, fmt, prec,
                            vol.elements, vol.activation_width_sum, static_cast<size_t>(count));
                    });
            }

            const int seat_rows = concurrent_seats > 1 ? std::max(1, rows / concurrent_seats) : rows;
            const auto state_phase = (phase == PlanningMainForwardPhase::Decode && seat_rows > 1)
                ? PlanningMainForwardPhase::Prefill : phase;
            for (const auto &state : compilePlanningForwardStateWork(model_, devices[index], state_phase, {seat_rows, context}))
            {
                cost.ordinary[state.layer] += static_cast<double>(concurrent_seats) * medianSeconds(participant.discovery_rank,participant.device,[&](int observed_rank,DeviceId observed) {
                    const auto &fp32=std::get<PlanningFP32ArithmeticObservations>(
                        arithmetic_.serviceFor(observed_rank,observed).observation);
                    const auto &memory=std::get<PlanningMemoryBandwidthObservation>(
                        weights_.streamingEvidence().serviceFor(observed_rank,observed).observation);
                    return planningStateServiceSeconds(state,fp32,memory);
                });
                // Two residual additions per transformer block across all flattened rows.
                cost.ordinary[state.layer] += scalarSeconds(participant.discovery_rank, participant.device, rows,
                    2.0 * rows * profile.d_model, 6.0 * sizeof(float) * rows * profile.d_model);
            }
            struct SsdLayerPricing
            {
                double coverage = 1.0;
                double raw_bytes_per_expert = 0.0;
            };
            std::unordered_map<int, SsdLayerPricing> ssd_layers;
            if (participant.device.is_cpu())
            {
                const auto &rank_plan = candidate.rankPlans().at(static_cast<std::size_t>(participant.execution_rank));
                for (const auto &entry : rank_plan.runtime.cpu_expert_storage_geometries)
                {
                    if (!entry.geometry || entry.device != participant.device)
                        continue;
                    const auto &geom = *entry.geometry;
                    const auto &geom_layers = geom.layers();
                    const auto &class_indices = geom.layerClassIndices();
                    const auto &classes = geom.classes();
                    for (std::size_t li = 0; li < geom_layers.size(); ++li)
                    {
                        const auto &spec = geom_layers[li];
                        const auto &cls = classes.at(class_indices.at(li));
                        const double coverage = cls.total_logical_experts > 0
                            ? std::clamp(static_cast<double>(cls.admitted_slots) /
                                             static_cast<double>(cls.total_logical_experts),
                                         0.0, 1.0)
                            : 1.0;
                        const double raw_bytes = static_cast<double>(
                            spec.gate_raw_bytes_per_expert +
                            spec.up_raw_bytes_per_expert +
                            spec.down_raw_bytes_per_expert);
                        ssd_layers[spec.layer_idx] = SsdLayerPricing{coverage, raw_bytes};
                    }
                }
            }
            for (const auto &expert : participant.routed)
            {
                const auto expected = routedExpectation(expert, static_cast<size_t>(rows));
                cost.experts.at(expert.layer) = medianSeconds(participant.discovery_rank,participant.device,[&](int observed_rank,DeviceId observed) {
                    return use_skewed_prior
                        ? weights_.expertSecondsForExpectation(observed_rank, observed, expert, static_cast<size_t>(rows), expected)
                        : weights_.expertSeconds(observed_rank, observed, expert, static_cast<size_t>(rows));
                });
                if (const auto ssd_it = ssd_layers.find(expert.layer); ssd_it != ssd_layers.end())
                {
                    const double miss_rate = std::clamp(1.0 - ssd_it->second.coverage, 0.0, 1.0);
                    const double miss_bytes = miss_rate * expected.nonempty_experts * ssd_it->second.raw_bytes_per_expert;
                    if (miss_bytes > 0.0)
                    {
                        if (weights_.hasExpertStorageReadService(participant.discovery_rank))
                        {
                            cost.ssd_io.at(expert.layer) += weights_.expertStorageReadSeconds(
                                participant.discovery_rank, miss_bytes);
                            result.qualifications.insert(
                                "CPU SSD routed-expert misses priced with measured cold random-read storage service (uniform miss bound, no prefetch overlap credit)");
                        }
                        else
                        {
                            cost.ssd_io.at(expert.layer) += weights_.memorySeconds(
                                participant.discovery_rank, participant.device, miss_bytes) * 10.0;
                            result.qualifications.insert(
                                "CPU SSD routed-expert misses priced with conservative unmeasured storage proxy (10x DRAM streaming)");
                        }
                    }
                }
                cost.routed.at(expert.layer) = &expert;
            }
        }

        // A link estimate never changes physical host membership or the actual
        // selected transport. Same-node mapped epochs and remote host MPI stay
        // distinct. Native links use the original directed pair matrix, not
        // another subgroup's allreduce timing or a reverse-direction estimate.
        const auto exchange = [&](size_t source, size_t target, size_t outgoing, size_t incoming, bool mapped) {
            const auto &a = work[source];
            const auto &b = work[target];
            if (a.discovery_rank == b.discovery_rank && a.device == b.device) return 0.0;
            const auto topology = inventory_.connectionBetweenRanks(a.discovery_rank, b.discovery_rank);
            const bool same_node = topology.locality() != RankConnectionLocality::CrossNode;
            if (!mapped && a.discovery_rank == b.discovery_rank && a.device.is_gpu() && b.device.type == a.device.type)
            {
                result.qualifications.insert("same-process GPU point-to-point placement uses physical peer copies or measured host-leg composition; request and reply remain dependent; native collective protocol timing is separate");
                const auto request = communication_.physicalPeerTransfer(a.discovery_rank, a.device, b.device, outgoing);
                const auto reply = communication_.physicalPeerTransfer(a.discovery_rank, b.device, a.device, incoming);
                result.qualifications.insert(request.evidence);
                result.qualifications.insert(reply.evidence);
                return request.seconds + reply.seconds;
            }
            double seconds = 0;
            const auto staging = [&](const auto &gpu, int pages, MappedTransferDirection direction, size_t bytes) {
                return communication_.hostTransfer(gpu.discovery_rank, gpu.device, pages,
                    mapped && same_node ? PlanningHostTransferMechanism::MappedKernel : PlanningHostTransferMechanism::DMA,
                    direction, bytes).seconds;
            };
            if (mapped && same_node)
            {
                result.qualifications.insert("node-local activation epochs use directed mapped-byte primitives; packet/control overhead not separately fitted");
                if (staging_stripes >= 2 && a.device.is_gpu() && b.device.is_gpu())
                {
                    const double out_d2h = staging(a, b.discovery_rank, MappedTransferDirection::DeviceToHost, outgoing);
                    const double out_h2d = staging(b, b.discovery_rank, MappedTransferDirection::HostToDevice, outgoing);
                    const double in_d2h = staging(b, a.discovery_rank, MappedTransferDirection::DeviceToHost, incoming);
                    const double in_h2d = staging(a, a.discovery_rank, MappedTransferDirection::HostToDevice, incoming);
                    seconds += planningStripedHostTransferSeconds(out_d2h, out_h2d, staging_stripes, stripe_overhead);
                    seconds += planningStripedHostTransferSeconds(in_d2h, in_h2d, staging_stripes, stripe_overhead);
                    result.qualifications.insert("host-staged GPU-GPU exchange prices S-stripe full-duplex D2H/H2D overlap");
                }
                else
                {
                    if (a.device.is_gpu())
                    {
                        seconds += staging(a, b.discovery_rank, MappedTransferDirection::DeviceToHost, outgoing);
                        seconds += staging(a, a.discovery_rank, MappedTransferDirection::HostToDevice, incoming);
                    }
                    if (b.device.is_gpu())
                    {
                        seconds += staging(b, b.discovery_rank, MappedTransferDirection::HostToDevice, outgoing);
                        seconds += staging(b, a.discovery_rank, MappedTransferDirection::DeviceToHost, incoming);
                    }
                }
                if (a.device.is_cpu()) seconds += weights_.memorySeconds(a.discovery_rank, a.device, double(outgoing) + incoming);
                if (b.device.is_cpu()) seconds += weights_.memorySeconds(b.discovery_rank, b.device, double(outgoing) + incoming);
            }
            else
            {
                if (a.discovery_rank != b.discovery_rank)
                {
                    result.qualifications.insert("host exchanges retain one measured directed control RTT; collective/PP traffic uses an explicit serial request-reply proxy");
                    seconds += communication_.mpiExchange({a.discovery_rank, b.discovery_rank, outgoing, incoming}).seconds;
                }
                if (a.device.is_gpu())
                {
                    seconds += staging(a, a.discovery_rank, MappedTransferDirection::DeviceToHost, outgoing);
                    seconds += staging(a, a.discovery_rank, MappedTransferDirection::HostToDevice, incoming);
                }
                if (b.device.is_gpu())
                {
                    seconds += staging(b, b.discovery_rank, MappedTransferDirection::HostToDevice, outgoing);
                    seconds += staging(b, b.discovery_rank, MappedTransferDirection::DeviceToHost, incoming);
                }
            }
            if (!std::isfinite(seconds) || seconds <= 0)
                throw std::invalid_argument("A nonlocal request edge has no positive measured service basis");
            return seconds;
        };

        const auto reduction = [&](const std::vector<size_t> &group) {
            if (group.size() <= 1) return 0.0;
            const auto &root = work[group.front()];
            const bool native = root.device.is_gpu() && std::all_of(group.begin(), group.end(), [&](size_t index) {
                return work[index].discovery_rank == root.discovery_rank && work[index].device.type == root.device.type;
            });
            if (native)
            {
                std::vector<DeviceId> endpoints;
                for (size_t index : group) endpoints.push_back(work[index].device);
                result.qualifications.insert("TP reductions retain measured native allreduce fixed latency and topology-scaled live FP32 payload service, with shared PCIe cut bounds");
                const auto prediction = communication_.calibratedNativeAllreduce(root.discovery_rank, endpoints,
                    profile.d_model, rows, PlanningAllreducePrecision::FP32);
                result.qualifications.insert(prediction.evidence);
                return prediction.seconds;
            }
            double seconds = 0;
            const size_t bytes = payload(double(rows) * profile.d_model * sizeof(float));
            for (size_t index = 1; index < group.size(); ++index)
                seconds += exchange(group.front(), group[index], bytes, bytes, false);
            return seconds;
        };

        /**
         * @brief Price the declared projection exchange, not a complete-FFN output sum.
         *
         * The production counted gather broadcasts each owner's extent and
         * live records through its original native communicator. Original
         * physical peer/host service supplies a serial-broadcast proxy; shared
         * PCIe cuts account for aggregate unique fragments. Column publication
         * is a lossless gather, not another floating reduction. No inferred
         * native forwarding schedule is presented as a measured algorithm.
         */
        const auto projectionCommunication = [&](const std::vector<size_t> &group, int layer) {
            if (group.size() < 2) throw std::logic_error("Projection cost has no complete GPU domain");
            const auto &root = work[group.front()];
            const auto *first = local[group.front()].routed[layer];
            if (!first || !first->projection_ownership)
                throw std::logic_error("Projection cost has no admitted source ownership");
            const auto topology = devices[group.front()].projection_exchange_topology;
            if (!topology) throw std::logic_error("Projection cost is missing original counted topology");
            std::vector<DeviceId> endpoints;
            std::vector<double> records;
            const auto geometry = first->projection_ownership->geometry();
            if (rows > std::numeric_limits<int>::max() / first->routes_per_token)
                throw std::overflow_error("Projection live route geometry exceeds its packet ABI");
            const bool floating = !native_quantised_formats::forQuantType(first->gate_up_down[2].executionFormat());
            const MoEGroupedIntermediateLayout layout{
                floating ? MoEGroupedIntermediateEncoding::FP32 : MoEGroupedIntermediateEncoding::BlockQ8FP32Scales,
                static_cast<uint32_t>(geometry.intermediate_columns),
                static_cast<uint32_t>(rows * first->routes_per_token), static_cast<uint32_t>(group.size())};
            if (!layout.compactValid()) throw std::logic_error("Projection cost has invalid packet geometry");
            for (size_t index : group)
            {
                const auto *expert = local[index].routed[layer];
                if (!expert || !expert->projection_ownership || work[index].discovery_rank != root.discovery_rank ||
                    work[index].device.type != root.device.type || (!devices[index].projection_exchange_topology ||
                     !devices[index].projection_exchange_topology->sameRoutes(*topology)) ||
                    expert->projection_ownership->geometry() != geometry ||
                    expert->projection_ownership->participants() != static_cast<int>(group.size()))
                    throw std::logic_error("Projection cost cannot substitute foreign domain/ownership evidence");
                endpoints.push_back(work[index].device);
                records.push_back(routedExpectation(*expert, static_cast<size_t>(rows)).routed_rows);
            }
            const auto nativeVolume = [&](std::span<const size_t> owner_bytes) {
                const auto prediction = communication_.calibratedNativeCountedAllgather(root.discovery_rank, endpoints, owner_bytes);
                result.qualifications.insert(prediction.evidence);
                return prediction.seconds;
            };
            std::vector<size_t> intermediate_bytes;
            for (double count : records)
                intermediate_bytes.push_back(count > 0 ? payload(count * layout.compactRecordWords() * sizeof(uint32_t)) : 0);
            // The measured counted protocol already contains every root's
            // extent, payload and completion. Charging an additional metadata
            // gather would count that control twice, including empty owners.
            result.qualifications.insert("projection intermediate uses measured native counted gather; live extents and completion charged once");
            const double intermediate = nativeVolume(intermediate_bytes);
            result.qualifications.insert("projection per-role work extrapolates complete-FFN measured rate; gate/up quota and all-expert down slices remain distinct");
            const size_t column_bytes = payload(double(rows) * geometry.model_columns * sizeof(float) / group.size());
            const auto columns = communication_.calibratedNativeAllgather(root.discovery_rank, endpoints, column_bytes);
            result.qualifications.insert(columns.evidence);
            return intermediate + columns.seconds;
        };

        std::vector<double> entries, terminals;
        for (const auto &cost : local) { entries.push_back(cost.entry); terminals.push_back(cost.terminal); }
        const double entry_seconds = planningIndependentSeconds(entries);
        const double terminal_seconds = planningIndependentSeconds(terminals);
        result.compute = entry_seconds + terminal_seconds;
        result.stage_seconds.push_back(entry_seconds);
        std::vector<int> stage_layers(1, 0);
        std::optional<std::size_t> ple_stage;
        std::vector<size_t> previous;
        for (int layer = 0; layer < layers; ++layer)
        {
            std::optional<size_t> overlay_root;
            if (const auto overlay = candidate.expertLayer(layer))
            {
                const auto &placement = overlay->placement;
                const auto bindings = MoEOverlayCapacityAdmission::boundParticipants(placement);
                const auto root = std::find_if(bindings.begin(), bindings.end(), [&](const auto &binding) {
                    return binding.participant_id == placement.continuation_domain_spec.logical_root_participant;
                });
                if (root == bindings.end()) throw std::logic_error("Request overlay has no bound logical root");
                for (size_t index = 0; index < work.size(); ++index)
                    if (work[index].execution_rank == root->world_rank && work[index].device == root->device &&
                        work[index].first_layer <= layer && work[index].last_layer >= layer)
                        overlay_root = index;
                if (!overlay_root) throw std::logic_error("Request overlay root is not a compiled participant");
            }
            std::vector<size_t> continuation, tp;
            std::vector<double> ordinary, experts, ssd_io;
            for (size_t index = 0; index < work.size(); ++index)
            {
                if (work[index].first_layer > layer || work[index].last_layer < layer) continue;
                ordinary.push_back(local[index].ordinary[layer]);
                experts.push_back(local[index].experts[layer]);
                ssd_io.push_back(local[index].ssd_io[layer]);
                if (devices[index].execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
                {
                    continuation.push_back(index);
                    if (denseSharded(devices[index], phase)) tp.push_back(index);
                }
            }
            if (continuation.empty()) throw std::logic_error("Request layer has no compiled continuation owner");
            if (!previous.empty() && previous != continuation)
            {
                // PP carries the residual trunk between complete decoder stages.
                // HC expands that trunk without expanding compute-H allreduces.
                const auto width = profile.residualWidth();
                if (width <= 0) throw std::invalid_argument("Pipeline boundary has no residual-trunk width");
                const double hop = exchange(previous.front(), continuation.front(),
                    payload(double(rows) * width * sizeof(float)), 1, false);
                result.communication += hop;
                result.boundary_seconds.push_back(hop);
                result.stage_seconds.push_back(0.0);
                stage_layers.push_back(0);
            }
            const double layer_compute_before = result.compute;
            const double layer_comm_before = result.communication;
            const double layer_ssd_io_before = result.ssd_expert_io;
            if (layer == 0)
            {
                const bool embedding_sharded = std::any_of(continuation.begin(), continuation.end(), [&](size_t i) {
                    return std::any_of(work[i].ordinary.begin(), work[i].ordinary.end(), [&](const auto &operation) {
                        const auto *embedding = std::get_if<PlanningEmbeddingWeight>(&operation);
                        return embedding && embedding->weight.geometry.matrix()->rows < size_t(profile.vocab_size);
                    });
                });
                if (embedding_sharded) result.communication += reduction(continuation);
            }
            // For disjoint whole-expert (Apportioned / GateUpOwnedDownColumns) tiers
            // with P >= 2 participants behind this layer join, replace the Jensen-
            // violating max_i E[X_i] mean with the Dubhashi-Ranjan negative-
            // association lower bound on E[max_i X_i]. TensorSharded and Replicated
            // cohorts execute identical top-k routes per participant (zero skew).
            std::map<int, std::vector<size_t>> apportioned_tiers;
            for (size_t index = 0; index < work.size(); ++index)
            {
                if (work[index].first_layer > layer || work[index].last_layer < layer) continue;
                const auto *expert = local[index].routed[layer];
                if (!expert || expert->shard_work || expert->execution_shares.size() != 1u ||
                    expert->execution_shares.front().execution() != PlanningExpertExecution::OwnedExperts)
                    continue;
                apportioned_tiers[expert->execution_shares.front().tierIndex()].push_back(index);
            }
            for (const auto &[tier, members] : apportioned_tiers)
            {
                if (members.size() < 2u) continue;
                std::vector<int> counts;
                counts.reserve(members.size());
                int max_owned = 0;
                for (const size_t idx : members)
                {
                    const int c = local[idx].routed[layer]->execution_shares.front().experts();
                    counts.push_back(c);
                    max_owned = std::max(max_owned, c);
                }
                if (max_owned <= 0) continue;
                const auto &sample_expert = *local[members.front()].routed[layer];
                const auto barrier = planningApportionedTierMaxExpectation(
                    sample_expert.expert_count, sample_expert.routes_per_token, counts, static_cast<size_t>(rows));
                for (const size_t idx : members)
                {
                    if (local[idx].routed[layer]->execution_shares.front().experts() != max_owned) continue;
                    const double barrier_seconds = medianSeconds(work[idx].discovery_rank, work[idx].device,
                        [&](int observed_rank, DeviceId observed) {
                            return weights_.expertSecondsForExpectation(observed_rank, observed,
                                *local[idx].routed[layer], static_cast<size_t>(rows), barrier);
                        });
                    experts.push_back(barrier_seconds);
                }
                result.qualifications.insert("apportioned whole-expert tiers price Dubhashi-Ranjan negative-association barrier makespan E[max_i X_i]");
            }
            result.compute += planningIndependentSeconds(ordinary) + planningIndependentSeconds(experts);
            result.ssd_expert_io += planningIndependentSeconds(ssd_io);
            result.communication += reduction(tp); // Attention row-parallel join.
            // Recover each original cohort in the reduction order admitted for
            // this layer. A tier's logical quota is repeated across its physical
            // fragments, but its final reduction belongs to the whole cohort.
            std::map<int, std::vector<size_t>> shard_groups;
            for (size_t index = 0; index < local.size(); ++index)
            {
                const auto *expert = local[index].routed[layer];
                if (!expert || !expert->shard_work) continue;
                const auto &shard = *expert->shard_work;
                auto [group, inserted] = shard_groups.try_emplace(shard.tier_index,
                    shard.cohort->participants().size(), local.size());
                if ((!inserted && group->second.size() != shard.cohort->participants().size()) ||
                    group->second.at(shard.member) != local.size())
                    throw std::logic_error("Tensor-shard cost received a duplicate or foreign cohort member");
                group->second[shard.member] = index;
            }
            bool continuation_shards = false;
            for (const auto &[tier, group] : shard_groups)
            {
                if (std::find(group.begin(), group.end(), local.size()) != group.end())
                    throw std::logic_error("Tensor-shard cost requires its complete original cohort");
                const auto &first = *local[group.front()].routed[layer];
                const auto &cohort = first.shard_work->cohort;
                for (const auto member : group)
                {
                    const auto &shard = *local[member].routed[layer]->shard_work;
                    if (shard.cohort != cohort)
                        throw std::logic_error("Tensor-shard work has conflicting original cohort bindings");
                }
                if (devices[group.front()].execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
                {
                    if (continuation_shards || group.size() != continuation.size() ||
                        !std::is_permutation(group.begin(), group.end(), continuation.begin()))
                        throw std::logic_error("Tensor-shard FFN requires every original continuation member");
                    const bool has_external_tier = std::any_of(local.begin(), local.end(), [&](const auto &endpoint) {
                        const auto *expert = endpoint.routed[layer];
                        return expert && (!expert->shard_work || expert->shard_work->tier_index != tier);
                    });
                    if (has_external_tier)
                    {
                        if (!overlay_root || std::find(group.begin(), group.end(), *overlay_root) == group.end())
                            throw std::logic_error("Mixed tensor-shard FFN has no admitted continuation root");
                        const auto routes = std::ceil(routedExpectation(first, static_cast<size_t>(rows)).routed_rows);
                        const auto shard_bytes = payload(routes * profile.d_model * sizeof(float));
                        for (const auto member : group)
                            if (member != *overlay_root)
                                result.communication += exchange(member, *overlay_root, shard_bytes, payload(0), true);
                        // Shared/dense publication still uses its native service;
                        // the only route exchange is the selected shard slots.
                        result.communication += reduction(group);
                        result.qualifications.insert("mixed tensor-shard FFN gathers live mapped cohort route slots at the continuation root");
                    }
                    else
                    {
                        result.communication += reduction(group);
                        result.qualifications.insert("tensor-shard FFN uses one live FP32 sum across the original cohort; native reduction service proxy");
                    }
                    continuation_shards = true;
                }
                else if (work[group.front()].device.is_cpu())
                {
                    // CPU members emit a live, unweighted route record per
                    // local contribution. Only member zero returns canonical
                    // weighted rows to the continuation after the rooted gather.
                    const auto records = std::ceil(routedExpectation(first, static_cast<size_t>(rows)).routed_rows);
                    const auto bytes = payload(records *
                        canonical_moe_route_record::recordWidth(profile.d_model) * sizeof(float));
                    for (size_t member = 1; member < group.size(); ++member)
                        result.communication += exchange(group[member], group.front(), bytes, payload(0), false);
                    result.qualifications.insert("CPU tensor-shard cohort uses one rooted live-record gather; original directed host service proxy");
                }
                else throw std::logic_error("Tensor-sharded GPU experts require their original continuation cohort");
            }
            if (!continuation_shards)
            {
                result.communication += reduction(tp); // Ordinary FFN/shared join.
                const bool projection = std::any_of(continuation.begin(), continuation.end(), [&](size_t index) {
                    return local[index].routed[layer] && local[index].routed[layer]->projection_ownership &&
                        local[index].routed[layer]->projection_ownership->hasMovableProjectionSet();
                });
                if (projection) result.communication += projectionCommunication(continuation, layer);
            }
            // Ordinary TP replicas do not become a sparse overlay: their
            // row-parallel joins were already charged above. Overlay routing
            // uses its bound logical root, never vector order or discovery rank.
            //
            // Same-node GPU-to-GPU mapped followers share one physical-row
            // dispatch buffer written once by the continuation root under the
            // production wire ABI (ExactQ8 dispatch when quantized and d_model%32==0;
            // FixedPoint32Adaptive16 per-token pre-folded return on MainPrefill rows>1),
            // and execute concurrently on independent follower PCIe links while the
            // root gathers all follower returns.
            uint64_t shared_gpu_rows = 0u;
            uint64_t shared_gpu_row_bytes = 0u;
            uint64_t shared_gpu_root_meta_bytes = 0u;
            uint64_t shared_gpu_root_reply_bytes = 0u;
            double max_gpu_follower_leg_s = 0.0;
            double max_gpu_follower_h2d_s = 0.0;
            double max_gpu_follower_d2h_s = 0.0;
            int shared_gpu_pages_rank = -1;
            bool any_same_node_gpu_follower = false;
            for (size_t index = 0; index < work.size(); ++index)
            {
                const auto *expert = local[index].routed[layer];
                if (!overlay_root || !expert || index == *overlay_root ||
                    devices[index].execution_role != DeviceExecutionMemoryRole::RoutedExpertParticipant) continue;
                const auto expected = routedExpectation(*expert, static_cast<size_t>(rows));
                // Expected routes bound compact unique rows. Canonical route
                // return preserves each expert contribution rather than an
                // unrelated maximum packet/buffer capacity.
                const auto entries = static_cast<uint64_t>(std::ceil(expected.routed_rows));
                const auto unique_rows = std::min<uint64_t>(rows, entries);
                const auto dispatch = moeOverlayDispatchPayloadBytes(unique_rows, entries, profile.d_model);
                const auto return_entries = expert->shard_work && expert->shard_work->member != 0 ? 0 : entries;
                const auto reply = moeOverlayReturnPayloadBytes(return_entries, profile.d_model);
                if (entries && (!dispatch || (return_entries && !reply)))
                    throw std::overflow_error("Planning overlay traffic does not fit the production packet ABI");
                const auto &root_work = work[*overlay_root];
                const auto &follower_work = work[index];
                const bool same_node_gpu =
                    root_work.device.is_gpu() && follower_work.device.is_gpu() &&
                    !(root_work.discovery_rank == follower_work.discovery_rank &&
                      root_work.device == follower_work.device) &&
                    inventory_.connectionBetweenRanks(root_work.discovery_rank, follower_work.discovery_rank)
                            .locality() != RankConnectionLocality::CrossNode;
                if (!same_node_gpu)
                {
                    result.communication += exchange(*overlay_root, index, payload(dispatch), payload(reply), true);
                    continue;
                }
                const bool quantized_routed =
                    native_quantised_formats::forQuantType(expert->gate_up_down[0].executionFormat()) != nullptr;
                const bool use_q8_dispatch = quantized_routed && (profile.d_model % 32 == 0);
                const bool use_fp16_return =
                    use_q8_dispatch && phase == PlanningMainForwardPhase::Prefill && rows > 1;
                const uint64_t row_bytes = use_q8_dispatch
                    ? (static_cast<uint64_t>(profile.d_model) / 32u) * 36u
                    : static_cast<uint64_t>(profile.d_model) * sizeof(float);
                const uint64_t meta_bytes = unique_rows == 0u
                    ? 0u
                    : (unique_rows * sizeof(int32_t) + (unique_rows + 1u) * sizeof(int32_t) +
                       entries * (3u * sizeof(int32_t) + sizeof(float)));
                const uint64_t follower_dispatch_bytes = meta_bytes + unique_rows * row_bytes;
                const uint64_t follower_reply_bytes = return_entries == 0u
                    ? 0u
                    : (use_fp16_return
                           ? moeOverlayReturnPayloadBytesWithPolicy(
                                 unique_rows, return_entries, profile.d_model, /*fp16_row_folded=*/true)
                           : reply);
                const double f_h2d = communication_.hostTransfer(
                    follower_work.discovery_rank, follower_work.device, follower_work.discovery_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::HostToDevice,
                    payload(follower_dispatch_bytes)).seconds;
                const double f_d2h = communication_.hostTransfer(
                    follower_work.discovery_rank, follower_work.device, root_work.discovery_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::DeviceToHost,
                    payload(follower_reply_bytes)).seconds;
                shared_gpu_rows = std::min<uint64_t>(rows, shared_gpu_rows + unique_rows);
                shared_gpu_row_bytes = std::max(shared_gpu_row_bytes, row_bytes);
                shared_gpu_root_meta_bytes += meta_bytes;
                shared_gpu_root_reply_bytes += follower_reply_bytes;
                max_gpu_follower_h2d_s = std::max(max_gpu_follower_h2d_s, f_h2d);
                max_gpu_follower_d2h_s = std::max(max_gpu_follower_d2h_s, f_d2h);
                max_gpu_follower_leg_s = std::max(max_gpu_follower_leg_s, f_h2d + f_d2h);
                if (shared_gpu_pages_rank < 0) shared_gpu_pages_rank = follower_work.discovery_rank;
                any_same_node_gpu_follower = true;
            }
            if (any_same_node_gpu_follower)
            {
                const auto &root_work = work[*overlay_root];
                const uint64_t root_dispatch_bytes =
                    shared_gpu_root_meta_bytes + shared_gpu_rows * shared_gpu_row_bytes;
                const double root_d2h = communication_.hostTransfer(
                    root_work.discovery_rank, root_work.device, shared_gpu_pages_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::DeviceToHost,
                    payload(root_dispatch_bytes)).seconds;
                const double root_h2d = communication_.hostTransfer(
                    root_work.discovery_rank, root_work.device, root_work.discovery_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::HostToDevice,
                    payload(shared_gpu_root_reply_bytes)).seconds;
                double gpu_overlay_s = 0.0;
                if (staging_stripes >= 2)
                {
                    gpu_overlay_s =
                        planningStripedHostTransferSeconds(root_d2h, max_gpu_follower_h2d_s, staging_stripes, stripe_overhead) +
                        planningStripedHostTransferSeconds(max_gpu_follower_d2h_s, root_h2d, staging_stripes, stripe_overhead);
                    result.qualifications.insert("host-staged GPU-GPU exchange prices S-stripe full-duplex D2H/H2D overlap");
                }
                else
                {
                    gpu_overlay_s = root_d2h + max_gpu_follower_leg_s + root_h2d;
                }
                if (!std::isfinite(gpu_overlay_s) || gpu_overlay_s <= 0.0)
                    throw std::invalid_argument("A nonlocal request edge has no positive measured service basis");
                result.communication += gpu_overlay_s;
                result.qualifications.insert("node-local activation epochs use directed mapped-byte primitives; packet/control overhead not separately fitted");
                result.qualifications.insert("same-node GPU mapped overlay shares physical-row dispatch once and runs followers concurrently under production wire compaction");
            }
            result.stage_seconds.back() +=
                (result.compute - layer_compute_before) +
                (result.communication - layer_comm_before) +
                (result.ssd_expert_io - layer_ssd_io_before);
            ++stage_layers.back();
            if (const auto *qfn = qwen4exp::memoryGeometry(profile);
                qfn && layer == static_cast<int>(qfn->ple_decoder_layer))
                ple_stage = result.stage_seconds.size() - 1u;
            previous = std::move(continuation);
        }
        result.stage_seconds.back() += terminal_seconds;
        // Ordinary operands deliberately exclude the immutable table's
        // capacity. This mandatory typed pass accounts for each live native
        // read, decoded output and admitted source/consumer channel before a
        // request estimate can escape. Missing services remain fatal.
        const auto lookup = pricePlanningImmutableLookupWork(model_, candidate, static_cast<size_t>(rows), weights_, communication_);
        result.compute += lookup.compute_seconds;
        result.communication += lookup.communication_seconds;
        const double lookup_total = lookup.compute_seconds + lookup.communication_seconds;
        if (lookup_total > 0.0 && layers > 0)
        {
            if (ple_stage && *ple_stage < result.stage_seconds.size())
                result.stage_seconds[*ple_stage] += lookup_total;
            else
                for (std::size_t s = 0; s < result.stage_seconds.size(); ++s)
                    result.stage_seconds[s] += lookup_total * (static_cast<double>(stage_layers[s]) / static_cast<double>(layers));
        }
        result.qualifications.insert(lookup.qualifications.begin(), lookup.qualifications.end());
        return result;
    }

    PlanningRequestCostModel::InvocationCost PlanningRequestCostModel::mtpDraftHopInvocation(
        const AdmittedOrchestrationCandidate &candidate, double context, int concurrent_seats) const
    {
        InvocationCost result;
        const auto &profile = model_.memoryProfile();
        const int main_layers = model_.mainLayerCount();
        const int total_layers = profile.totalLayerCount();
        if (total_layers <= main_layers) return result;

        const auto work = compilePlanningMTPDraftHopWork(model_, candidate);
        const auto &devices = candidate.devicePlans();
        if (work.size() != devices.size()) throw std::logic_error("MTP draft-hop work lost participant identity");
        const int predictor_layers = total_layers - main_layers;
        const int rows = std::max(1, concurrent_seats);
        const auto &mtp = candidate.config().mtp;
        const bool sidecar_replicated =
            mtp.sidecar_dense_policy == MTPSidecarDensePolicy::ReplicatedPerParticipant;

        struct ParticipantCost
        {
            double terminal = 0;
            std::vector<double> ordinary, experts;
            std::vector<const PlanningRoutedExpertWeightWork *> routed;
        };
        std::vector<ParticipantCost> local(work.size());
        for (size_t index = 0; index < work.size(); ++index)
        {
            const auto &participant = work[index];
            auto &cost = local[index];
            cost.ordinary.resize(predictor_layers);
            cost.experts.resize(predictor_layers);
            cost.routed.resize(predictor_layers);
            if (participant.ordinary.empty() && participant.routed.empty()) continue;

            using FusedProjectionKey = std::tuple<int, std::string, FloatingActivationOperandPrecision, int>;
            struct FusedProjectionVolume { double elements = 0; double activation_width_sum = 0; };
            std::map<FusedProjectionKey, FusedProjectionVolume> fused_gpu_projections;

            for (const auto &operation : participant.ordinary)
                std::visit([&](const auto &value) {
                    using Operation = std::decay_t<decltype(value)>;
                    const auto &weight = value.weight;
                    const int count = planningWeightInvocationRows(weight.role, rows);
                    double seconds = 0;
                    if constexpr (std::is_same_v<Operation, PlanningUnclassifiedWeight>)
                        throw std::invalid_argument("Unclassified MTP draft-hop work: " + weight.source_name);
                    else if constexpr (std::is_same_v<Operation, PlanningProjectionWeight> ||
                                       std::is_same_v<Operation, PlanningRouterWeight>)
                    {
                        const auto &shape = *weight.geometry.matrix();
                        const bool fused_layer_gpu = participant.device.is_gpu() &&
                            weight.layer >= main_layers && weight.layer < total_layers &&
                            weight.role != WeightRole::LMHead;
                        if (fused_layer_gpu)
                        {
                            auto &vol = fused_gpu_projections[{weight.layer - main_layers, std::string(weight.executionFormat()),
                                weight.operand_precision, count}];
                            vol.elements += static_cast<double>(shape.rows) * shape.columns;
                            vol.activation_width_sum += static_cast<double>(shape.rows + shape.columns);
                        }
                        else
                        {
                            seconds = medianSeconds(participant.discovery_rank, participant.device,
                                [&](int observed_rank, DeviceId observed) {
                                    return weights_.projectionSeconds(observed_rank, observed, weight, count);
                                });
                        }
                        if constexpr (std::is_same_v<Operation, PlanningRouterWeight>)
                        {
                            seconds += scalarSeconds(participant.discovery_rank, participant.device, count,
                                double(count) * shape.rows * (5 + profile.expert_used_count),
                                sizeof(float) * double(count) * (shape.rows + 2 * profile.expert_used_count));
                        }
                        if (weight.role == WeightRole::FFNGate || weight.role == WeightRole::SharedExpertGate)
                            seconds += scalarSeconds(participant.discovery_rank, participant.device, count,
                                6.0 * count * shape.rows, 3.0 * sizeof(float) * count * shape.rows);
                        if (weight.role == WeightRole::LMHead)
                            seconds += scalarSeconds(participant.discovery_rank, participant.device, count,
                                5.0 * count * profile.vocab_size, 3.0 * sizeof(float) * count * profile.vocab_size);
                    }
                    else if constexpr (std::is_same_v<Operation, PlanningEmbeddingWeight>)
                    {
                        const auto &shape = weight.geometry.matrix();
                        if (!shape || !shape->rows) throw std::invalid_argument("MTP embedding work lacks table geometry");
                        const double share = double(shape->rows) / profile.vocab_size;
                        seconds = scalarSeconds(participant.discovery_rank, participant.device, count,
                            2.0 * count * shape->columns * share,
                            count * (parameterBytes(weight) / shape->rows * share + sizeof(float) * profile.d_model));
                    }
                    else
                    {
                        const double elements = weight.geometry.elements();
                        const bool extension_norm = weight.role == WeightRole::HyperConnectionNorm ||
                            weight.role == WeightRole::SparseIndexerNorm || weight.role == WeightRole::PerLayerEmbeddingNorm;
                        const bool norm = extension_norm || weight.role == WeightRole::Norm || weight.role == WeightRole::OutputNorm;
                        double coordinates = extension_norm ? elements : norm ? std::max(elements, double(profile.d_model)) : elements;
                        if (const auto *qfn = qwen4exp::memoryGeometry(profile);
                            weight.role == WeightRole::SparseIndexerNorm && qfn)
                            coordinates *= weight.source_name.ends_with(".indexer.q_norm.weight")
                                ? qfn->indexer_query_heads : qfn->indexer_key_heads;
                        const double operations = weight.role == WeightRole::GDNSsmParam ? 0 :
                            count * coordinates * (norm ? 8.0 :
                                weight.role == WeightRole::SharedExpertInputGate || weight.role == WeightRole::PerLayerEmbeddingConvolution ? 2.0 : 1.0);
                        seconds = scalarSeconds(participant.discovery_rank, participant.device, count, operations,
                            parameterBytes(weight) + 2.0 * sizeof(float) * count * coordinates);
                    }
                    if (weight.layer < 0) cost.terminal += seconds;
                    else
                    {
                        const int offset = weight.layer - main_layers;
                        if (offset < 0 || offset >= predictor_layers)
                            throw std::invalid_argument("MTP draft-hop operation outside predictor layers");
                        cost.ordinary[offset] += seconds;
                    }
                }, operation);

            for (const auto &[key, vol] : fused_gpu_projections)
            {
                const auto &[offset, fmt, prec, count] = key;
                cost.ordinary[offset] += medianSeconds(participant.discovery_rank, participant.device,
                    [&](int observed_rank, DeviceId observed) {
                        return weights_.projectionVolumeSeconds(observed_rank, observed, fmt, prec,
                            vol.elements, vol.activation_width_sum, static_cast<size_t>(count));
                    });
            }

            if (!participant.ordinary.empty())
            {
                for (const auto &state : compilePlanningMTPDraftHopStateWork(model_, devices[index], mtp, context))
                {
                    const int offset = state.layer - main_layers;
                    if (offset < 0 || offset >= predictor_layers) continue;
                    cost.ordinary[offset] += static_cast<double>(rows) * medianSeconds(participant.discovery_rank, participant.device,
                        [&](int observed_rank, DeviceId observed) {
                            const auto &fp32 = std::get<PlanningFP32ArithmeticObservations>(
                                arithmetic_.serviceFor(observed_rank, observed).observation);
                            const auto &memory = std::get<PlanningMemoryBandwidthObservation>(
                                weights_.streamingEvidence().serviceFor(observed_rank, observed).observation);
                            return planningStateServiceSeconds(state, fp32, memory);
                        });
                    cost.ordinary[offset] += scalarSeconds(participant.discovery_rank, participant.device, rows,
                        2.0 * rows * profile.d_model, 6.0 * sizeof(float) * rows * profile.d_model);
                }
            }
            for (const auto &expert : participant.routed)
            {
                const int offset = expert.layer - main_layers;
                if (offset < 0 || offset >= predictor_layers) continue;
                cost.experts[offset] = medianSeconds(participant.discovery_rank, participant.device,
                    [&](int observed_rank, DeviceId observed) {
                        return weights_.expertSeconds(observed_rank, observed, expert, rows);
                    });
                cost.routed[offset] = &expert;
            }
        }

        const auto exchange = [&](size_t source, size_t target, size_t outgoing, size_t incoming, bool mapped) {
            const auto &a = work[source];
            const auto &b = work[target];
            if (a.discovery_rank == b.discovery_rank && a.device == b.device) return 0.0;
            const auto topology = inventory_.connectionBetweenRanks(a.discovery_rank, b.discovery_rank);
            const bool same_node = topology.locality() != RankConnectionLocality::CrossNode;
            if (!mapped && a.discovery_rank == b.discovery_rank && a.device.is_gpu() && b.device.type == a.device.type)
            {
                return communication_.physicalPeerTransfer(a.discovery_rank, a.device, b.device, outgoing).seconds +
                    communication_.physicalPeerTransfer(a.discovery_rank, b.device, a.device, incoming).seconds;
            }
            double seconds = 0;
            const auto staging = [&](const auto &gpu, int pages, MappedTransferDirection direction, size_t bytes) {
                return communication_.hostTransfer(gpu.discovery_rank, gpu.device, pages,
                    mapped && same_node ? PlanningHostTransferMechanism::MappedKernel : PlanningHostTransferMechanism::DMA,
                    direction, bytes).seconds;
            };
            if (mapped && same_node)
            {
                if (a.device.is_gpu())
                {
                    seconds += staging(a, b.discovery_rank, MappedTransferDirection::DeviceToHost, outgoing);
                    seconds += staging(a, a.discovery_rank, MappedTransferDirection::HostToDevice, incoming);
                }
                if (b.device.is_gpu())
                {
                    seconds += staging(b, b.discovery_rank, MappedTransferDirection::HostToDevice, outgoing);
                    seconds += staging(b, a.discovery_rank, MappedTransferDirection::DeviceToHost, incoming);
                }
                if (a.device.is_cpu()) seconds += weights_.memorySeconds(a.discovery_rank, a.device, double(outgoing) + incoming);
                if (b.device.is_cpu()) seconds += weights_.memorySeconds(b.discovery_rank, b.device, double(outgoing) + incoming);
            }
            else
            {
                if (a.discovery_rank != b.discovery_rank)
                    seconds += communication_.mpiExchange({a.discovery_rank, b.discovery_rank, outgoing, incoming}).seconds;
                if (a.device.is_gpu())
                {
                    seconds += staging(a, a.discovery_rank, MappedTransferDirection::DeviceToHost, outgoing);
                    seconds += staging(a, a.discovery_rank, MappedTransferDirection::HostToDevice, incoming);
                }
                if (b.device.is_gpu())
                {
                    seconds += staging(b, b.discovery_rank, MappedTransferDirection::HostToDevice, outgoing);
                    seconds += staging(b, b.discovery_rank, MappedTransferDirection::DeviceToHost, incoming);
                }
            }
            return seconds;
        };

        const auto reductionWidth = [&](const std::vector<size_t> &group, int width) {
            if (group.size() <= 1) return 0.0;
            const auto &root = work[group.front()];
            const bool native = root.device.is_gpu() && std::all_of(group.begin(), group.end(), [&](size_t index) {
                return work[index].discovery_rank == root.discovery_rank && work[index].device.type == root.device.type;
            });
            if (native)
            {
                std::vector<DeviceId> endpoints;
                for (size_t index : group) endpoints.push_back(work[index].device);
                return communication_.calibratedNativeAllreduce(root.discovery_rank, endpoints,
                    width, rows, PlanningAllreducePrecision::FP32).seconds;
            }
            double seconds = 0;
            const size_t bytes = payload(double(rows) * width * sizeof(float));
            for (size_t index = 1; index < group.size(); ++index)
                seconds += exchange(group.front(), group[index], bytes, bytes, false);
            return seconds;
        };

        std::vector<double> terminals;
        std::vector<size_t> tail_continuation;
        for (size_t index = 0; index < work.size(); ++index)
        {
            terminals.push_back(local[index].terminal);
            if (!work[index].ordinary.empty() &&
                devices[index].execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
                tail_continuation.push_back(index);
        }
        result.compute += planningIndependentSeconds(terminals);
        const bool tail_full_head = !tail_continuation.empty() &&
            (devices[tail_continuation.front()].mtp_terminal_logits_layout ==
                 MTPTerminalLogitsLayout::FullVocabularyPerParticipant ||
             std::find(devices[tail_continuation.front()].additional_weight_sets.begin(),
                       devices[tail_continuation.front()].additional_weight_sets.end(),
                       AdditionalPersistentWeightSet::ReplicatedDenseDecode) !=
                 devices[tail_continuation.front()].additional_weight_sets.end());
        if (tail_continuation.size() > 1 && !tail_full_head)
        {
            // VocabularySharded LMHead argmax runs a compact 2-float (value, index) native allgather.
            const auto &root = work[tail_continuation.front()];
            const bool native = root.device.is_gpu() && std::all_of(tail_continuation.begin(), tail_continuation.end(),
                [&](size_t index) {
                    return work[index].discovery_rank == root.discovery_rank && work[index].device.type == root.device.type;
                });
            if (native)
            {
                std::vector<DeviceId> endpoints;
                for (size_t index : tail_continuation) endpoints.push_back(work[index].device);
                result.communication += communication_.calibratedNativeAllgather(
                    root.discovery_rank, endpoints, static_cast<size_t>(rows) * 2u * sizeof(float)).seconds;
            }
            else
            {
                result.communication += reductionWidth(tail_continuation, 2);
            }
        }

        for (int offset = 0; offset < predictor_layers; ++offset)
        {
            const int layer = main_layers + offset;
            std::optional<size_t> overlay_root;
            const bool layer_has_routed = std::any_of(local.begin(), local.end(),
                [offset](const auto &entry) { return entry.routed[offset] != nullptr; });
            if (layer_has_routed)
            {
                if (const auto overlay = candidate.expertLayer(layer))
                {
                    const auto &placement = overlay->placement;
                    const auto bindings = MoEOverlayCapacityAdmission::boundParticipants(placement);
                    const auto root = std::find_if(bindings.begin(), bindings.end(), [&](const auto &binding) {
                        return binding.participant_id == placement.continuation_domain_spec.logical_root_participant;
                    });
                    if (root != bindings.end())
                        for (size_t index = 0; index < work.size(); ++index)
                            if (work[index].execution_rank == root->world_rank && work[index].device == root->device)
                                overlay_root = index;
                }
            }
            std::vector<size_t> tp;
            std::vector<double> ordinary, experts;
            std::map<int, std::vector<size_t>> apportioned_tiers;
            for (size_t index = 0; index < work.size(); ++index)
            {
                if (work[index].first_layer > layer || work[index].last_layer < layer) continue;
                ordinary.push_back(local[index].ordinary[offset]);
                experts.push_back(local[index].experts[offset]);
                if (devices[index].execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
                    !sidecar_replicated && denseSharded(devices[index], PlanningMainForwardPhase::Decode))
                    tp.push_back(index);
                const auto *expert = local[index].routed[offset];
                if (expert && !expert->shard_work && expert->execution_shares.size() == 1u &&
                    expert->execution_shares.front().execution() == PlanningExpertExecution::OwnedExperts)
                    apportioned_tiers[expert->execution_shares.front().tierIndex()].push_back(index);
            }
            for (const auto &[tier, members] : apportioned_tiers)
            {
                if (members.size() < 2u) continue;
                std::vector<int> counts;
                int max_owned = 0;
                for (const size_t idx : members)
                {
                    const int c = local[idx].routed[offset]->execution_shares.front().experts();
                    counts.push_back(c);
                    max_owned = std::max(max_owned, c);
                }
                if (max_owned <= 0) continue;
                const auto &sample_expert = *local[members.front()].routed[offset];
                const auto barrier = planningApportionedTierMaxExpectation(
                    sample_expert.expert_count, sample_expert.routes_per_token, counts, rows);
                for (const size_t idx : members)
                {
                    if (local[idx].routed[offset]->execution_shares.front().experts() != max_owned) continue;
                    experts.push_back(medianSeconds(work[idx].discovery_rank, work[idx].device,
                        [&](int observed_rank, DeviceId observed) {
                            return weights_.expertSecondsForExpectation(observed_rank, observed,
                                *local[idx].routed[offset], rows, barrier);
                        }));
                }
            }
            result.compute += planningIndependentSeconds(ordinary) + planningIndependentSeconds(experts);
            result.communication += reductionWidth(tp, profile.d_model); // Sidecar attention TP join (zero when replicated).

            std::map<int, std::vector<size_t>> shard_groups;
            for (size_t index = 0; index < local.size(); ++index)
            {
                const auto *expert = local[index].routed[offset];
                if (!expert || !expert->shard_work) continue;
                const auto &shard = *expert->shard_work;
                auto [group, inserted] = shard_groups.try_emplace(shard.tier_index,
                    shard.cohort->participants().size(), local.size());
                group->second[shard.member] = index;
            }
            bool continuation_shards = false;
            for (const auto &[tier, group] : shard_groups)
            {
                if (std::find(group.begin(), group.end(), local.size()) != group.end()) continue;
                if (devices[group.front()].execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
                {
                    result.communication += reductionWidth(group, profile.d_model);
                    continuation_shards = true;
                }
            }
            if (!continuation_shards)
                result.communication += reductionWidth(tp, profile.d_model); // Sidecar FFN join.

            uint64_t shared_gpu_rows = 0u;
            uint64_t shared_gpu_root_meta_bytes = 0u;
            uint64_t shared_gpu_root_reply_bytes = 0u;
            double max_gpu_follower_leg_s = 0.0;
            int shared_gpu_pages_rank = -1;
            bool any_same_node_gpu_follower = false;
            for (size_t index = 0; index < work.size(); ++index)
            {
                const auto *expert = local[index].routed[offset];
                if (!overlay_root || !expert || index == *overlay_root ||
                    devices[index].execution_role != DeviceExecutionMemoryRole::RoutedExpertParticipant) continue;
                const auto expected = expert->uniformExpectation(rows);
                const auto entries = static_cast<uint64_t>(std::ceil(expected.routed_rows));
                const auto unique_rows = std::min<uint64_t>(rows, entries);
                const auto dispatch = moeOverlayDispatchPayloadBytes(unique_rows, entries, profile.d_model);
                const auto return_entries = expert->shard_work && expert->shard_work->member != 0 ? 0 : entries;
                const auto reply = moeOverlayReturnPayloadBytes(return_entries, profile.d_model);
                const auto &root_work = work[*overlay_root];
                const auto &follower_work = work[index];
                const bool same_node_gpu =
                    root_work.device.is_gpu() && follower_work.device.is_gpu() &&
                    !(root_work.discovery_rank == follower_work.discovery_rank &&
                      root_work.device == follower_work.device) &&
                    inventory_.connectionBetweenRanks(root_work.discovery_rank, follower_work.discovery_rank)
                            .locality() != RankConnectionLocality::CrossNode;
                if (!same_node_gpu)
                {
                    result.communication += exchange(*overlay_root, index, payload(dispatch), payload(reply), true);
                    continue;
                }
                // MTPDraft keeps FP32 wire per MoEOverlayActivationEpochABI,
                // while sharing physical-row dispatch once and running followers concurrently.
                const uint64_t meta_bytes = unique_rows == 0u
                    ? 0u
                    : (unique_rows * sizeof(int32_t) + (unique_rows + 1u) * sizeof(int32_t) +
                       entries * (3u * sizeof(int32_t) + sizeof(float)));
                const double f_h2d = communication_.hostTransfer(
                    follower_work.discovery_rank, follower_work.device, follower_work.discovery_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::HostToDevice,
                    payload(dispatch)).seconds;
                const double f_d2h = communication_.hostTransfer(
                    follower_work.discovery_rank, follower_work.device, root_work.discovery_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::DeviceToHost,
                    payload(reply)).seconds;
                shared_gpu_rows = std::min<uint64_t>(rows, shared_gpu_rows + unique_rows);
                shared_gpu_root_meta_bytes += meta_bytes;
                shared_gpu_root_reply_bytes += reply;
                max_gpu_follower_leg_s = std::max(max_gpu_follower_leg_s, f_h2d + f_d2h);
                if (shared_gpu_pages_rank < 0) shared_gpu_pages_rank = follower_work.discovery_rank;
                any_same_node_gpu_follower = true;
            }
            if (any_same_node_gpu_follower)
            {
                const auto &root_work = work[*overlay_root];
                const uint64_t root_dispatch_bytes =
                    shared_gpu_root_meta_bytes + shared_gpu_rows * static_cast<uint64_t>(profile.d_model) * sizeof(float);
                const double root_d2h = communication_.hostTransfer(
                    root_work.discovery_rank, root_work.device, shared_gpu_pages_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::DeviceToHost,
                    payload(root_dispatch_bytes)).seconds;
                const double root_h2d = communication_.hostTransfer(
                    root_work.discovery_rank, root_work.device, root_work.discovery_rank,
                    PlanningHostTransferMechanism::MappedKernel, MappedTransferDirection::HostToDevice,
                    payload(shared_gpu_root_reply_bytes)).seconds;
                result.communication += root_d2h + max_gpu_follower_leg_s + root_h2d;
            }
        }
        return result;
    }

    OrchestrationCostEstimate PlanningRequestCostModel::evaluate(const AdmittedOrchestrationCandidate &candidate,
        const OrchestrationPlanningWorkload &workload) const
    {
        return evaluateCalibrated(candidate, workload, PlanningRoutingCalibration{});
    }

    OrchestrationCostEstimate PlanningRequestCostModel::evaluateCalibrated(
        const AdmittedOrchestrationCandidate &candidate,
        const OrchestrationPlanningWorkload &workload,
        const PlanningRoutingCalibration &calibration) const
    {
        workload.requireFitsContext(candidate.config().max_seq_len);
        const bool has_calibration = !calibration.expert_slot_probabilities.empty() ||
            calibration.mtp_acceptance.has_value() || calibration.host_staging_stripes >= 2;
        const PlanningRoutingCalibration *cal_ptr = has_calibration ? &calibration : nullptr;

        int admitted_row_cap = std::numeric_limits<int>::max();
        for (const auto &device : candidate.devicePlans())
        {
            if (device.activation_seq_len <= 0) throw std::logic_error("Request cost has no admitted row capacity");
            admitted_row_cap = std::min(admitted_row_cap, device.activation_seq_len);
            if (device.serial_routed_expert_compact_rows > 0)
                admitted_row_cap = std::min(admitted_row_cap, device.serial_routed_expert_compact_rows);
        }
        for (const auto &rank : candidate.rankPlans())
            if (rank.runtime.overlay_prefill_schedule.enabled())
                admitted_row_cap = std::min(admitted_row_cap, rank.runtime.overlay_prefill_schedule.graph_row_capacity);
        if (admitted_row_cap <= 0 || admitted_row_cap == std::numeric_limits<int>::max())
            throw std::logic_error("Request cost has no admitted row capacity");
        int capacity = std::min(workload.promptTokens(), admitted_row_cap);
        // Mirror runtime balanced multi-stage CPU PP microbatch pipelining so
        // automatic PP selection credits stage overlap accurately.
        {
            const auto &stages = candidate.config().pp_stage_definitions;
            const bool all_cpu = !candidate.devicePlans().empty() &&
                std::all_of(candidate.devicePlans().begin(), candidate.devicePlans().end(),
                    [](const auto &dev) { return dev.device.is_cpu(); });
            if (all_cpu && stages.size() >= 2u && workload.promptTokens() >= 128)
            {
                std::vector<int> stage_layers;
                std::vector<double> stage_compute_weights;
                stage_layers.reserve(stages.size());
                stage_compute_weights.reserve(stages.size());
                const auto &discovery_ranks = candidate.membership().discoveryRanks();
                bool all_weights_valid = true;
                for (const auto &stage : stages)
                {
                    stage_layers.push_back(stage.last_layer - stage.first_layer + 1);
                    if (all_weights_valid)
                    {
                        double w = 0.0;
                        std::set<int> counted_ranks;
                        for (const auto &dev : candidate.devicePlans())
                        {
                            if (dev.execution_role != DeviceExecutionMemoryRole::ContinuationGraph)
                                continue;
                            const int dev_first = std::max(0, dev.first_layer);
                            const int dev_last = dev.last_layer < 0 ? model_.mainLayerCount() - 1 : dev.last_layer;
                            if (dev_first != stage.first_layer || dev_last != stage.last_layer)
                                continue;
                            const int disc_rank = (dev.world_rank >= 0 &&
                                                   static_cast<std::size_t>(dev.world_rank) < discovery_ranks.size())
                                                      ? discovery_ranks[static_cast<std::size_t>(dev.world_rank)]
                                                      : dev.world_rank;
                            if (!counted_ranks.insert(disc_rank).second)
                                continue;
                            for (const auto &r : inventory_.ranks)
                            {
                                if (r.rank == disc_rank && r.cpu_cores > 0)
                                {
                                    w += static_cast<double>(r.cpu_cores);
                                    break;
                                }
                            }
                        }
                        if (w > 0.0)
                            stage_compute_weights.push_back(w);
                        else
                            all_weights_valid = false;
                    }
                }
                if (!all_weights_valid)
                    stage_compute_weights.clear();
                const int balanced_chunk = resolveBalancedCPUPPPrefillChunkRealTokens(
                    stage_layers, std::vector<int>{capacity}, workload.promptTokens(),
                    PrefillChunkWidthPolicy::RetainedPadding, stage_compute_weights);
                if (balanced_chunk > 0)
                    capacity = std::min(capacity, balanced_chunk);
            }
        }
        const int complete = workload.promptTokens() / capacity;
        const int tail = workload.promptTokens() % capacity;
        const auto full_chunk = invocation(candidate, PlanningMainForwardPhase::Prefill, capacity,
            0.5 * (complete - 1.0) * capacity, cal_ptr);
        std::optional<InvocationCost> tail_chunk;
        if (tail)
            tail_chunk = invocation(candidate, PlanningMainForwardPhase::Prefill, tail, double(complete) * capacity, cal_ptr);

        InvocationCost prefill = full_chunk;
        prefill.compute *= complete;
        prefill.communication *= complete;
        prefill.ssd_expert_io *= complete;
        if (tail_chunk)
        {
            prefill.compute += tail_chunk->compute;
            prefill.communication += tail_chunk->communication;
            prefill.ssd_expert_io += tail_chunk->ssd_expert_io;
            prefill.qualifications.insert(tail_chunk->qualifications.begin(), tail_chunk->qualifications.end());
        }
        double prefill_pipeline_bottleneck = 0.0;
        double prefill_seconds = InvocationCost::pipelinedPrefillSeconds(
            full_chunk, complete, tail_chunk ? &*tail_chunk : nullptr, &prefill_pipeline_bottleneck);
        const std::size_t pipeline_stages = full_chunk.stage_seconds.size();
        if (pipeline_stages >= 2u && (complete > 1 || (complete == 1 && tail > 0)))
            prefill.qualifications.insert("multi-stage chunked prefill prices synchronous pipeline overlap");

        // Price one-time per-request cold cache fills across admitted CPU SSD
        // routed-expert tiers so Resident always beats SSD when Resident fits
        // (even at 100% cache coverage) and higher cache coverage strictly
        // reduces total request SSD I/O whenever prompt + gen >= 2.
        std::size_t ssd_admitted_slots = 0u;
        std::size_t ssd_logical_experts = 0u;
        double ssd_cold_fill_io_s = 0.0;
        const double total_request_tokens =
            static_cast<double>(workload.promptTokens()) + static_cast<double>(workload.generationTokens());
        for (const auto &rank_plan : candidate.rankPlans())
        {
            if (rank_plan.runtime.cpu_expert_storage_geometries.empty())
                continue;
            const int discovery_rank = candidate.membership().discoveryRanks().at(
                static_cast<std::size_t>(rank_plan.rank));
            for (const auto &entry : rank_plan.runtime.cpu_expert_storage_geometries)
            {
                if (!entry.geometry || !entry.device.is_cpu())
                    continue;
                const auto &geom = *entry.geometry;
                const auto &geom_layers = geom.layers();
                const auto &class_indices = geom.layerClassIndices();
                const auto &classes = geom.classes();
                ssd_admitted_slots += geom.totalSlots();
                for (const auto &cls : classes)
                    ssd_logical_experts += cls.total_logical_experts;
                double cold_fill_bytes = 0.0;
                for (std::size_t li = 0; li < geom_layers.size(); ++li)
                {
                    const auto &spec = geom_layers[li];
                    const auto &cls = classes.at(class_indices.at(li));
                    const double coverage = cls.total_logical_experts > 0
                        ? std::clamp(static_cast<double>(cls.admitted_slots) /
                                         static_cast<double>(cls.total_logical_experts),
                                     0.0, 1.0)
                        : 1.0;
                    const double e = static_cast<double>(std::max(1, spec.num_experts));
                    const double k = static_cast<double>(std::clamp(spec.top_k, 1, std::max(1, spec.num_experts)));
                    const double distinct_in_request = (k >= e)
                        ? e
                        : e * (-std::expm1(total_request_tokens * std::log1p(-k / e)));
                    const double raw_bytes = static_cast<double>(
                        spec.gate_raw_bytes_per_expert +
                        spec.up_raw_bytes_per_expert +
                        spec.down_raw_bytes_per_expert);
                    cold_fill_bytes += coverage * distinct_in_request * raw_bytes;
                }
                if (cold_fill_bytes > 0.0)
                {
                    if (weights_.hasExpertStorageReadService(discovery_rank))
                    {
                        ssd_cold_fill_io_s += weights_.expertStorageReadSeconds(discovery_rank, cold_fill_bytes);
                        prefill.qualifications.insert(
                            "CPU SSD routed-expert misses priced with measured cold random-read storage service (uniform miss bound, no prefetch overlap credit)");
                    }
                    else
                    {
                        ssd_cold_fill_io_s += weights_.memorySeconds(discovery_rank, entry.device, cold_fill_bytes) * 10.0;
                        prefill.qualifications.insert(
                            "CPU SSD routed-expert misses priced with conservative unmeasured storage proxy (10x DRAM streaming)");
                    }
                }
            }
        }
        prefill_seconds += ssd_cold_fill_io_s;

        const double mean_decode_context =
            workload.promptTokens() + 0.5 * (workload.generationTokens() - 1.0);
        const double draft_hops = candidate.config().mtp.enabled && model_.memoryProfile().mtp_layer_count > 0
            ? planningMTPDraftHopsPerToken(candidate.config().mtp) : 0.0;

        int admitted_seats = 1;
        int decode_wave_row_cap = admitted_row_cap;
        for (const auto &device : candidate.devicePlans())
        {
            if (device.gpu_serving_request)
            {
                admitted_seats = std::max(admitted_seats, device.gpu_serving_request->seats);
                decode_wave_row_cap = std::min(decode_wave_row_cap,
                    static_cast<int>(gpuServingKernelRows(model_.memoryProfile())));
            }
            else if (device.packed_cpu_serving_request)
            {
                admitted_seats = std::max(admitted_seats, std::max(1, device.batch_size));
            }
        }
        const int requested_concurrency = workload.concurrentRequests();
        const int effective_batch = std::min(requested_concurrency, admitted_seats);

        const auto batchedDecodeWave = [&](int batch_seats, int verify_width, double verify_context) -> InvocationCost {
            const int max_seats = std::max(1, decode_wave_row_cap / std::max(1, verify_width));
            const int full_waves = batch_seats / max_seats;
            const int rem_seats = batch_seats % max_seats;
            InvocationCost total{};
            if (full_waves > 0)
            {
                const auto wave = invocation(candidate, PlanningMainForwardPhase::Decode,
                    max_seats * verify_width, verify_context, cal_ptr, max_seats);
                total.compute += wave.compute * full_waves;
                total.communication += wave.communication * full_waves;
                total.ssd_expert_io += wave.ssd_expert_io * full_waves;
                total.qualifications.insert(wave.qualifications.begin(), wave.qualifications.end());
            }
            if (rem_seats > 0)
            {
                const auto wave = invocation(candidate, PlanningMainForwardPhase::Decode,
                    rem_seats * verify_width, verify_context, cal_ptr, rem_seats);
                total.compute += wave.compute;
                total.communication += wave.communication;
                total.ssd_expert_io += wave.ssd_expert_io;
                total.qualifications.insert(wave.qualifications.begin(), wave.qualifications.end());
            }
            return total;
        };
        const auto batchedDraftHopWave = [&](int batch_seats, double hop_context) -> InvocationCost {
            const int max_seats = std::max(1, decode_wave_row_cap);
            const int full_waves = batch_seats / max_seats;
            const int rem_seats = batch_seats % max_seats;
            InvocationCost total{};
            if (full_waves > 0)
            {
                const auto wave = mtpDraftHopInvocation(candidate, hop_context, max_seats);
                total.compute += wave.compute * full_waves;
                total.communication += wave.communication * full_waves;
                total.ssd_expert_io += wave.ssd_expert_io * full_waves;
                total.qualifications.insert(wave.qualifications.begin(), wave.qualifications.end());
            }
            if (rem_seats > 0)
            {
                const auto wave = mtpDraftHopInvocation(candidate, hop_context, rem_seats);
                total.compute += wave.compute;
                total.communication += wave.communication;
                total.ssd_expert_io += wave.ssd_expert_io;
                total.qualifications.insert(wave.qualifications.begin(), wave.qualifications.end());
            }
            return total;
        };

        InvocationCost decode{};
        InvocationCost mtp_hop{};
        double decode_seconds_per_token = 0.0;
        double expected_emissions = 1.0;
        std::optional<int> batched_optimal_mtp_depth;
        if (effective_batch <= 1)
        {
            if (draft_hops > 0.0 && calibration.mtp_acceptance)
            {
                // Track 86: acceptance-adjusted effective MTP cost T_D = (V(D+1) + D * d) / E_D.
                const int draft_depth = std::max(1, static_cast<int>(std::lround(draft_hops)));
                const int verify_rows = std::max(1, std::min({decode_wave_row_cap, candidate.config().max_seq_len, draft_depth + 1}));
                const double verify_context = std::min(mean_decode_context,
                    std::max(0.0, static_cast<double>(candidate.config().max_seq_len - verify_rows)));
                decode = invocation(candidate, PlanningMainForwardPhase::Decode, verify_rows, verify_context, cal_ptr);
                mtp_hop = mtpDraftHopInvocation(candidate, mean_decode_context);
                expected_emissions = calibration.mtp_acceptance->expectedEmissions(draft_depth);
                decode_seconds_per_token = planningEffectiveMTPSecondsPerToken(
                    decode.seconds(), draft_depth, mtp_hop.seconds(), *calibration.mtp_acceptance);
                decode.compute = (decode.compute + static_cast<double>(draft_depth) * mtp_hop.compute) / expected_emissions;
                decode.communication = (decode.communication + static_cast<double>(draft_depth) * mtp_hop.communication) / expected_emissions;
                decode.ssd_expert_io = (decode.ssd_expert_io + static_cast<double>(draft_depth) * mtp_hop.ssd_expert_io) / expected_emissions;
                decode.qualifications.insert(mtp_hop.qualifications.begin(), mtp_hop.qualifications.end());
                decode.qualifications.insert("acceptance-adjusted MTP decode cost T_D = (V(D+1) + D * d) / E_D");
            }
            else
            {
                decode = invocation(candidate, PlanningMainForwardPhase::Decode, 1, mean_decode_context, cal_ptr);
                if (draft_hops > 0.0)
                {
                    mtp_hop = mtpDraftHopInvocation(candidate, mean_decode_context);
                    decode.compute += draft_hops * mtp_hop.compute;
                    decode.communication += draft_hops * mtp_hop.communication;
                    decode.ssd_expert_io += draft_hops * mtp_hop.ssd_expert_io;
                    decode.qualifications.insert(mtp_hop.qualifications.begin(), mtp_hop.qualifications.end());
                    decode.qualifications.insert("tail MTP draft-hop cost included (no assumed MTP acceptance)");
                }
                decode_seconds_per_token = decode.seconds();
            }
        }
        else if (draft_hops > 0.0 && calibration.mtp_acceptance)
        {
            // Track 112: batched continuous-serving MTP cost T_k(B) = (V(B, k+1) + k * d(B)) / (B * E_k).
            // In Dynamic/Observe mode, pick the optimal depth k* in {0..max_k} including k=0 gating.
            const auto mode = candidate.config().mtp.depth_policy.mode;
            const int fixed_depth = std::max(1, std::min({
                static_cast<int>(std::lround(draft_hops)),
                std::max(1, decode_wave_row_cap - 1),
                std::max(1, candidate.config().max_seq_len - 1)}));
            const bool dynamic_depth = (mode == MTPDepthPolicyMode::Dynamic || mode == MTPDepthPolicyMode::Observe);
            const int retained_cap = std::max(fixed_depth, resolveMTPRetainedDraftCapacity(candidate.config().mtp));
            const int max_k = std::min({retained_cap, static_cast<int>(serving_step::kMaxDrafts),
                std::max(0, decode_wave_row_cap - 1), std::max(0, candidate.config().max_seq_len - 1)});
            const int min_k = dynamic_depth ? 0 : fixed_depth;
            const int hi_k = dynamic_depth ? std::max(0, max_k) : fixed_depth;

            mtp_hop = batchedDraftHopWave(effective_batch, mean_decode_context);
            double best_t = std::numeric_limits<double>::infinity();
            int best_k = min_k;
            InvocationCost best_wave{};
            double best_emissions = 1.0;
            for (int k = min_k; k <= hi_k; ++k)
            {
                const int verify_width = k + 1;
                const double verify_context = std::min(mean_decode_context,
                    std::max(0.0, static_cast<double>(candidate.config().max_seq_len - verify_width)));
                auto wave = batchedDecodeWave(effective_batch, verify_width, verify_context);
                const double ek = calibration.mtp_acceptance->expectedEmissions(k);
                const double hop_total = k > 0 ? static_cast<double>(k) * mtp_hop.seconds() : 0.0;
                const double t = (wave.seconds() + hop_total) / (static_cast<double>(effective_batch) * ek);
                if (t < best_t)
                {
                    best_t = t;
                    best_k = k;
                    best_wave = std::move(wave);
                    best_emissions = ek;
                }
            }
            const double denom = static_cast<double>(effective_batch) * best_emissions;
            decode.compute = (best_wave.compute + static_cast<double>(best_k) * mtp_hop.compute) / denom;
            decode.communication = (best_wave.communication + static_cast<double>(best_k) * mtp_hop.communication) / denom;
            decode.ssd_expert_io = (best_wave.ssd_expert_io + static_cast<double>(best_k) * mtp_hop.ssd_expert_io) / denom;
            decode.qualifications = std::move(best_wave.qualifications);
            decode.qualifications.insert(mtp_hop.qualifications.begin(), mtp_hop.qualifications.end());
            decode.qualifications.insert(dynamic_depth
                ? "batched serving dynamic MTP minimizes (V(B,k+1)+k*d(B))/(B*E_k) over k in {0..max_k}"
                : "batched serving fixed MTP cost (V(B,D+1)+D*d(B))/(B*E_D)");
            decode_seconds_per_token = best_t;
            expected_emissions = best_emissions;
            if (dynamic_depth) batched_optimal_mtp_depth = best_k;
        }
        else
        {
            auto wave = batchedDecodeWave(effective_batch, 1, mean_decode_context);
            if (draft_hops > 0.0)
            {
                mtp_hop = batchedDraftHopWave(effective_batch, mean_decode_context);
                wave.compute += draft_hops * mtp_hop.compute;
                wave.communication += draft_hops * mtp_hop.communication;
                wave.ssd_expert_io += draft_hops * mtp_hop.ssd_expert_io;
                wave.qualifications.insert(mtp_hop.qualifications.begin(), mtp_hop.qualifications.end());
                wave.qualifications.insert("tail MTP draft-hop cost included (no assumed MTP acceptance)");
            }
            const double denom = static_cast<double>(effective_batch);
            decode.compute = wave.compute / denom;
            decode.communication = wave.communication / denom;
            decode.ssd_expert_io = wave.ssd_expert_io / denom;
            decode.qualifications = std::move(wave.qualifications);
            decode.qualifications.insert("batched serving decode amortizes shared weights over concurrent seats while scaling per-seat KV/recurrent state linearly");
            decode_seconds_per_token = decode.seconds();
        }
        std::ostringstream evidence;
        evidence << "bounded measured ranking; predictions, not model benchmarks; "
                 << (draft_hops > 0.0 && calibration.mtp_acceptance
                         ? (effective_batch > 1 ? "batched acceptance-adjusted MTP decode baseline; "
                                                : "acceptance-adjusted MTP decode baseline; ")
                         : (effective_batch > 1 ? "batched continuous-serving baseline (no assumed MTP acceptance); "
                                                : "serial main-forward baseline (no assumed MTP acceptance); "))
                 << "prefill_compute_s=" << prefill.compute << "; prefill_interconnect_s=" << prefill.communication
                 << "; mean_decode_compute_s=" << decode.compute << "; mean_decode_interconnect_s=" << decode.communication
                 << "; admitted_prefill_rows=" << capacity;
        if (ssd_logical_experts > 0u)
        {
            const double ssd_coverage = std::clamp(
                static_cast<double>(ssd_admitted_slots) / static_cast<double>(ssd_logical_experts), 0.0, 1.0);
            evidence << "; cpu_ssd_expert_slots=" << ssd_admitted_slots << "/" << ssd_logical_experts
                     << "; cpu_ssd_cache_coverage=" << ssd_coverage
                     << "; cpu_ssd_cold_fill_io_s=" << ssd_cold_fill_io_s
                     << "; cpu_ssd_prefill_io_s=" << prefill.ssd_expert_io
                     << "; cpu_ssd_mean_decode_io_s=" << decode.ssd_expert_io;
        }
        if (requested_concurrency > 1 || effective_batch > 1)
            evidence << "; serving_concurrency=" << requested_concurrency
                     << "; admitted_serving_seats=" << admitted_seats
                     << "; effective_decode_batch=" << effective_batch;
        if (pipeline_stages >= 2u)
            evidence << "; prefill_pipeline_stages=" << pipeline_stages
                     << "; prefill_pipeline_bottleneck_s=" << prefill_pipeline_bottleneck
                     << "; prefill_pipelined_s=" << prefill_seconds;
        if (draft_hops > 0.0)
        {
            evidence << "; mtp_draft_hops_per_tok=" << draft_hops
                     << "; mtp_draft_hop_compute_s=" << mtp_hop.compute
                     << "; mtp_draft_hop_interconnect_s=" << mtp_hop.communication;
            if (calibration.mtp_acceptance)
            {
                evidence << "; mtp_expected_emissions=" << expected_emissions
                         << "; mtp_effective_decode_s_per_tok=" << decode_seconds_per_token;
                if (batched_optimal_mtp_depth)
                    evidence << "; mtp_batched_optimal_depth=" << *batched_optimal_mtp_depth;
            }
        }
        evidence << "; mean-context roofline approximation";
        prefill.qualifications.insert(decode.qualifications.begin(), decode.qualifications.end());
        for (const auto &qualification : prefill.qualifications) evidence << "; " << qualification;
        return {workload, prefill_seconds, decode_seconds_per_token, evidence.str()};
    }
}
