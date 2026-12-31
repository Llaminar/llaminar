/**
 * @file BenchmarkRunner.cpp
 * @brief Implementation of benchmark runner for prefill/decode performance
 *
 * Measures warmed production requests and exports tokens, runtime-path evidence,
 * and the runner-resolved configuration. Result-owned setup arithmetic metadata
 * remains distinct from measured counters. Exact per-layer physical expert
 * selections survive as setup metadata without retaining runtime placement work.
 * Profiling remains separate from clean
 * timing; hardware default selection belongs to execution planning, not here.
 * Bounded transaction traces permit one fresh measured request per collector epoch,
 * preserving exact controller inputs without cross-request aggregation.
 * Opt-in terminal depth-window evidence describes measured eligible outcomes;
 * reset removes warmup windows without expanding per-transaction MTP telemetry.
 * @author David Sanftenberg
 * @date 2025
 */

#include "BenchmarkRunner.h"
#include "execution/runner/ObservedFixedPipelineEvidence.h"
#include "execution/qwen4exp/FixedHeadPipelineTerminalEvidence.h"
#include "config/OrchestrationConfigDocument.h"
#include "app/modes/PrefixMovementJson.h"
#include "Logger.h"
#include "DebugEnv.h"
#include "KernelProfiler.h"
#include "KVCacheProfiler.h"
#include "CUDAKernelProfiler.h"
#include "ROCmKernelProfiler.h"
#include "PerfStatsCollector.h"
#include "MTPDepthTransactionTraceCPU.h"
#include "Sha256.h"
#include "WeightLoadingProfiler.h"
#include "../execution/local_execution/graph/IGraphExecutor.h"

#include "../backends/BackendManager.h"
#include "../backends/IBackend.h"
#include "fort.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <print>
#include <sstream>
#include <stdexcept>
#include <numeric>
#include <limits>
#include <nlohmann/json.hpp>
#include <chrono>

namespace llaminar2
{

/** @copydoc observeFixedNativePipelineTerminal */
nlohmann::json observeFixedNativePipelineTerminal(const IOrchestrationRunner& runner,
    std::optional<std::uint64_t> expected_rows)
{
    const auto* model=runner.modelContextForDiagnostics();
    const auto placement=model?model->resolvedImmutableRowTablePlacement():nullptr;
    const auto* fixed=placement?placement->fixedHeadPipeline():nullptr;
    if(!fixed)throw std::invalid_argument("Observed fixed native pipeline has no original terminal geometry");
    const auto totals=qwen4exp::requireFixedHeadPipelineTerminalEvidence(
        PerfStatsCollector::snapshot({"immutable_lookup"}),*fixed,placement->extent().rowBytes(),expected_rows);
    nlohmann::json owners=nlohmann::json::object();
    for(const auto& [device,values]:totals)
        for(std::size_t metric=0;metric<values.size();++metric)
            owners[device][std::string(qwen4exp::kFixedHeadPipelineTerminalMetrics[metric])]=values[metric];
    return {{"schema","llaminar.fixed-native-pipeline-terminal.v1"},{"owners",std::move(owners)}};
}

    /**
     * @brief Maximum request submissions needed by the prefill graph lifecycle.
     *
     * A graph key can require one submission for Cold -> Warmup, one for
     * Warmup -> Ready/capture, and one Ready replay. Long segmented prompts
     * commonly cross all three edges inside one request. Preparation therefore
     * observes readiness after every submission and stops immediately instead
     * of always replaying the whole prompt three times.
     */
    static constexpr int kMaxPrefillGraphPreparationSubmissions = 3;

    // Log GPU memory on all GPUs (enabled via LLAMINAR_BENCH_MEM_LOG=1).
    static void logGPUMemorySnapshot(const char *label)
    {
        if (!debugEnv().runtime_debug.benchmark_memory_log)
            return;

        auto log_backend = [&](IBackend *b, const char *name)
        {
            if (!b)
                return;
            int n = b->deviceCount();
            for (int i = 0; i < n; ++i)
            {
                size_t free_b = b->deviceMemoryFree(i);
                size_t total_b = b->deviceMemoryTotal(i);
                if (total_b == 0)
                    continue;
                double free_mb = free_b / (1024.0 * 1024.0);
                double total_mb = total_b / (1024.0 * 1024.0);
                double used_mb = total_mb - free_mb;
                LOG_INFO("[MemProbe] " << label << " " << name << ":" << i
                                       << " used=" << std::fixed << std::setprecision(1) << used_mb
                                       << " MB free=" << free_mb << " MB / " << total_mb << " MB");
            }
        };
        log_backend(getCUDABackend(), "CUDA");
        log_backend(getROCmBackend(), "ROCm");
    }

    static bool hasPrefixOrMTPStats(const PrefixRuntimeStateSnapshot &snapshot)
    {
        return snapshot.prefix_cache_config_enabled ||
               snapshot.prefix_cache_ready ||
               snapshot.prefix_cache_bypassed ||
               snapshot.prefix_cache_lookups != 0 ||
               snapshot.prefix_cache_hits != 0 ||
               snapshot.prefix_cache_partial_hits != 0 ||
               snapshot.prefix_cache_misses != 0 ||
               snapshot.prefix_cache_matched_blocks != 0 ||
               snapshot.prefix_cache_matched_tokens != 0 ||
               snapshot.prefix_cache_stores != 0 ||
               snapshot.prefix_cache_inserts != 0 ||
               snapshot.prefix_cache_evictions != 0 ||
               snapshot.prefix_cache_promotions != 0 ||
               snapshot.prefix_cache_disk_hydrations != 0 ||
               snapshot.prefix_cache_terminal_state_hits != 0 ||
               snapshot.prefix_cache_ram_bytes != 0 ||
               snapshot.prefix_cache_device_bytes != 0 ||
               snapshot.prefix_cache_disk_bytes != 0 ||
               snapshot.prefix_cache_hybrid_state_bytes != 0 ||
               snapshot.prefix_cache_mtp_state_bytes != 0 ||
               snapshot.prefix_cache_bypasses != 0 ||
               snapshot.prefix_cache_unsupported_backend_bypasses != 0 ||
               snapshot.prefix_cache_fingerprint_bypasses != 0 ||
               snapshot.prefix_cache_terminal_state_bypasses != 0 ||
               snapshot.prefix_request.enabled ||
               snapshot.prefix_request.requested_tokens != 0 ||
               snapshot.prefix_request.matched_tokens != 0 ||
               snapshot.prefix_request.bypassed ||
               snapshot.mtp_config_enabled ||
               snapshot.mtp_bypassed ||
               snapshot.mtp_draft_steps != 0 ||
               snapshot.mtp_accepted_tokens != 0 ||
               snapshot.mtp_rejected_tokens != 0 ||
               snapshot.mtp_rollbacks != 0 ||
               snapshot.mtp_bypasses != 0 ||
               snapshot.mtp_verifier_runs != 0 ||
               snapshot.mtp_verifier_token_count != 0 ||
               snapshot.mtp_transaction_commits != 0 ||
               snapshot.mtp_transaction_rollbacks != 0 ||
               snapshot.mtp_transaction_validation_failures != 0 ||
               snapshot.mtp_unsafe_verifier_state_rejections != 0 ||
               snapshot.mtp_depth_policy_windows != 0 ||
               snapshot.mtp_depth_policy_updates != 0 ||
               snapshot.mtp_depth_policy_promotions != 0 ||
               snapshot.mtp_depth_policy_demotions != 0 ||
               snapshot.mtp_depth_policy_utility_returns != 0 ||
               snapshot.mtp_depth_policy_utility_keeps != 0 ||
               snapshot.mtp_depth_policy_utility_probes != 0 ||
               snapshot.mtp_depth_policy_observe_recommendations != 0 ||
               snapshot.mtp_request.enabled ||
               snapshot.mtp_request.bypassed ||
               snapshot.mtp_request.adaptive_depth_enabled ||
               snapshot.mtp_request.draft_steps != 0 ||
               snapshot.mtp_request.accepted_tokens != 0 ||
               snapshot.mtp_request.rejected_tokens != 0 ||
               snapshot.mtp_request.rollbacks != 0 ||
               snapshot.prefill_chunk_schedules != 0 ||
               snapshot.prefill_chunk_successful_schedules != 0 ||
               snapshot.prefill_chunks != 0 ||
               snapshot.prefill_chunk_real_tokens != 0 ||
               snapshot.prefill_chunk_padded_tokens != 0 ||
               snapshot.prefill_chunk_failures != 0 ||
               !snapshot.prefill_graphs.empty();
    }

    static nlohmann::json prefixRequestToJson(const PrefixCacheRequestSummary &request)
    {
        nlohmann::json result{
            {"enabled", request.enabled},
            {"bypassed", request.bypassed},
            {"bypass_reason", request.bypass_reason},
            {"hit", request.hit},
            {"partial_hit", request.partial_hit},
            {"requested_tokens", request.requested_tokens},
            {"matched_tokens", request.matched_tokens},
            {"matched_blocks", request.matched_blocks},
            {"terminal_logits_restored", request.terminal_logits_restored},
            {"terminal_hidden_restored", request.terminal_hidden_restored},
            {"mtp_state_restored", request.mtp_state_restored},
            {"hybrid_state_restored", request.hybrid_state_restored},
            {"storage_tier", request.storage_tier},
            {"admission_movement_epoch", request.admission_placement_epochs.earliest()},
            {"admission_latest_movement_epoch", request.admission_placement_epochs.latest()},
            {"completion_movement_epoch", request.completion_movement_epoch},
            {"crossed_movement_epoch", request.crossedMovementEpoch()},
        };
        if (!request.movement_stages.empty())
        {
            result["admission_movement_epoch"] = nullptr;
            result["admission_latest_movement_epoch"] = nullptr;
            result["completion_movement_epoch"] = nullptr;
            result["movement_epochs"] = prefixMovementStagesJson(request.movement_stages);
        }
        return result;
    }

    static nlohmann::json mtpRequestToJson(const MTPRequestSummary &request)
    {
        return nlohmann::json{
            {"enabled", request.enabled},
            {"bypassed", request.bypassed},
            {"bypass_reason", request.bypass_reason},
            {"verify_mode", request.verify_mode},
            {"stochastic_verify", request.stochastic_verify},
            {"adaptive_depth_enabled", request.adaptive_depth_enabled},
            {"method", request.method},
            {"source", request.source},
            {"depth_policy_mode", request.depth_policy_mode},
            {"current_depth", request.current_depth},
            {"min_depth", request.min_depth},
            {"max_depth", request.max_depth},
            {"depth_policy_updates", request.depth_policy_updates},
            {"last_depth_policy_reason", request.last_depth_policy_reason},
            {"draft_steps", request.draft_steps},
            {"accepted_tokens", request.accepted_tokens},
            {"rejected_tokens", request.rejected_tokens},
            {"rollbacks", request.rollbacks},
            {"acceptance_rate", request.acceptance_rate},
            {"stochastic_accept_tests", request.stochastic_accept_tests},
            {"stochastic_accepts", request.stochastic_accepts},
            {"stochastic_residual_samples", request.stochastic_residual_samples},
            {"stochastic_terminal_samples", request.stochastic_terminal_samples},
            {"stochastic_acceptance_rate", request.stochastic_acceptance_rate},
        };
    }

    /**
     * @brief Fraction of attempted speculative draft tokens accepted by verification.
     * @param accepted_tokens Actual accepted draft tokens in this measured window.
     * @param draft_steps Actual attempted drafts, including rejected suffix work.
     * @return Accepted drafts divided by attempted drafts, or zero without attempts.
     *
     * The legacy rejected_tokens field counts rejected transactions on the
     * captured path. It cannot reconstruct token attempts at depth above one.
     */
    static double mtpTokenAcceptanceRate(uint64_t accepted_tokens, uint64_t draft_steps)
    {
        return draft_steps > 0
                   ? static_cast<double>(accepted_tokens) / static_cast<double>(draft_steps)
                   : 0.0;
    }

    static bool prefillGraphProbeShowsCaptureOrReplay(
        const PrefixRuntimeStateSnapshot &snapshot)
    {
        return std::any_of(
            snapshot.prefill_graphs.begin(),
            snapshot.prefill_graphs.end(),
            [](const PrefillGraphRuntimeProbe &probe)
            {
                /*
                 * Lifecycle observations are historical evidence; readiness is
                 * current executable state. In particular, a segmented prefill
                 * may retain its last "replay" observation after the underlying
                 * graph has been invalidated. Require the backend-neutral probe
                 * to prove a live, non-empty Ready executable before benchmark
                 * setup or the HTTP/server readiness surface can call it usable.
                 */
                return probe.phase == "ready" &&
                       probe.node_count > 0 &&
                       probe.capture_count > 0 &&
                       probe.replay_count > 0 &&
                       (probe.capture_phase == "capture" ||
                        probe.capture_phase == "replay");
            });
    }

    /**
     * @brief Prove that one measured prefill used only already-captured graphs.
     *
     * The setup gate above proves that a graph exists. A throughput sample has
     * a stronger contract: every participant/chunk observed before the sample
     * must advance its replay counter, no capture counter may change, and the
     * final phase must remain ready/replay. Comparing stable probe identity in
     * order also rejects cache replacement disguised as a successful replay.
     */
    static bool prefillGraphProbeShowsReplayAdvance(
        const PrefixRuntimeStateSnapshot &before,
        const PrefixRuntimeStateSnapshot &after,
        std::string *reason)
    {
        const auto fail = [&](std::string message) -> bool
        {
            if (reason)
                *reason = std::move(message);
            return false;
        };

        if (before.prefill_graphs.empty() || after.prefill_graphs.empty())
            return fail("prefill graph probe is empty");
        if (before.prefill_graphs.size() != after.prefill_graphs.size())
        {
            return fail(
                "prefill graph entry count changed from " +
                std::to_string(before.prefill_graphs.size()) + " to " +
                std::to_string(after.prefill_graphs.size()));
        }

        const auto same_identity = [](
            const PrefillGraphRuntimeProbe &lhs,
            const PrefillGraphRuntimeProbe &rhs)
        {
            return lhs.domain_id == rhs.domain_id &&
                   lhs.participant_id == rhs.participant_id &&
                   lhs.chunk_index == rhs.chunk_index &&
                   lhs.bucket_seq_len == rhs.bucket_seq_len &&
                   lhs.real_token_count == rhs.real_token_count &&
                   lhs.placement_epoch == rhs.placement_epoch &&
                   lhs.topology_signature == rhs.topology_signature;
        };
        const auto ready_executable = [](
            const PrefillGraphRuntimeProbe &probe)
        {
            return probe.phase == "ready" &&
                   probe.node_count > 0 &&
                   probe.capture_count > 0 &&
                   probe.replay_count > 0;
        };

        size_t prior_ready_count = 0;
        for (size_t index = 0; index < before.prefill_graphs.size(); ++index)
        {
            const auto &prior = before.prefill_graphs[index];
            if (!ready_executable(prior))
                continue;
            ++prior_ready_count;

            const auto current_it = std::find_if(
                after.prefill_graphs.begin(),
                after.prefill_graphs.end(),
                [&](const PrefillGraphRuntimeProbe &candidate)
                {
                    return same_identity(prior, candidate);
                });
            if (current_it == after.prefill_graphs.end())
            {
                return fail(
                    "ready prefill graph identity disappeared at probe " +
                    std::to_string(index));
            }
            const auto &current = *current_it;
            if (current.capture_count != prior.capture_count)
            {
                return fail(
                    "prefill graph captured during measurement at probe " +
                    std::to_string(index));
            }
            if (current.replay_count <= prior.replay_count)
            {
                return fail(
                    "prefill graph replay counter did not advance at probe " +
                    std::to_string(index));
            }
            if (current.phase != "ready" ||
                current.capture_phase != "replay")
            {
                return fail(
                    "prefill graph did not finish in ready/replay phase at probe " +
                    std::to_string(index));
            }
        }

        if (prior_ready_count == 0)
            return fail("prefill graph probe contains no ready executable");

        for (const auto &current : after.prefill_graphs)
        {
            if (!ready_executable(current))
                continue;
            const bool existed_before = std::any_of(
                before.prefill_graphs.begin(),
                before.prefill_graphs.end(),
                [&](const PrefillGraphRuntimeProbe &prior)
                {
                    return ready_executable(prior) &&
                           same_identity(prior, current);
                });
            if (!existed_before)
                return fail("a new prefill graph became ready during measurement");
        }
        return true;
    }

    static std::string summarizePrefillGraphProbe(
        const PrefixRuntimeStateSnapshot &snapshot)
    {
        uint64_t warmups = 0;
        uint64_t captures = 0;
        uint64_t replays = 0;
        uint64_t ready_entries = 0;
        std::string last_phase = "none";
        std::string last_domain;
        std::string last_reject_stage;
        std::string last_reject_type;
        for (const auto &probe : snapshot.prefill_graphs)
        {
            warmups += probe.warmup_count;
            captures += probe.capture_count;
            replays += static_cast<uint64_t>(std::max(0, probe.replay_count));
            if (probe.phase == "ready")
                ++ready_entries;
            if (!probe.capture_phase.empty())
                last_phase = probe.capture_phase;
            if (!probe.domain_id.empty())
                last_domain = probe.domain_id;
            if (!probe.reject_stage_name.empty())
                last_reject_stage = probe.reject_stage_name;
            if (!probe.reject_stage_type.empty())
                last_reject_type = probe.reject_stage_type;
        }

        std::ostringstream out;
        out << "entries=" << snapshot.prefill_graphs.size()
            << " ready=" << ready_entries
            << " warmups=" << warmups
            << " captures=" << captures
            << " replays=" << replays
            << " last_phase=" << last_phase;
        if (!last_domain.empty())
            out << " domain=" << last_domain;
        if (!last_reject_stage.empty())
            out << " reject_stage=" << last_reject_stage;
        if (!last_reject_type.empty())
            out << " reject_type=" << last_reject_type;
        return out.str();
    }

    static nlohmann::json prefillGraphProbeToJson(
        const PrefillGraphRuntimeProbe &probe)
    {
        return nlohmann::json{
            {"forward_cache_valid", probe.forward_cache_valid},
            {"prefill_cache_initialized", probe.prefill_cache_initialized},
            {"phase", probe.phase},
            {"cache_size", probe.cache_size},
            {"node_count", probe.node_count},
            {"replay_count", probe.replay_count},
            {"warmup_count", probe.warmup_count},
            {"initialized_count", probe.initialized_count},
            {"capture_count", probe.capture_count},
            {"eviction_count", probe.eviction_count},
            {"observation_valid", probe.observation_valid},
            {"chunk_index", probe.chunk_index},
            {"bucket_seq_len", probe.bucket_seq_len},
            {"real_token_start", probe.real_token_start},
            {"real_token_count", probe.real_token_count},
            {"real_token_end", probe.real_token_end},
            {"domain_id", probe.domain_id},
            {"participant_id", probe.participant_id},
            {"placement_epoch", probe.placement_epoch},
            {"topology_signature", probe.topology_signature},
            {"capture_phase", probe.capture_phase},
            {"recapture_reason", probe.recapture_reason},
            {"reject_stage_name", probe.reject_stage_name},
            {"reject_stage_type", probe.reject_stage_type},
        };
    }

    static nlohmann::json prefillGraphSummaryToJson(
        const PrefixRuntimeStateSnapshot &snapshot)
    {
        uint64_t warmups = 0;
        uint64_t captures = 0;
        uint64_t replays = 0;
        uint64_t ready_entries = 0;
        nlohmann::json entries = nlohmann::json::array();
        for (const auto &probe : snapshot.prefill_graphs)
        {
            warmups += probe.warmup_count;
            captures += probe.capture_count;
            replays += static_cast<uint64_t>(std::max(0, probe.replay_count));
            if (probe.phase == "ready")
                ++ready_entries;
            entries.push_back(prefillGraphProbeToJson(probe));
        }

        return nlohmann::json{
            {"required", debugEnv().execution.prefill_graph_required},
            {"captured_or_replayed", prefillGraphProbeShowsCaptureOrReplay(snapshot)},
            {"entries", snapshot.prefill_graphs.size()},
            {"ready_entries", ready_entries},
            {"warmups", warmups},
            {"captures", captures},
            {"replays", replays},
            {"probes", std::move(entries)},
        };
    }

    /**
     * @brief Select measured diagnostics and exact retained immutable setup families for JSON.
     * @return Existing runtime filters plus the original per-layer physical expert selections.
     *
     * The exact terminal depth-policy family carries eligible window counts;
     * unrelated per-transaction MTP counters remain outside this snapshot.
     * Immutable lookup and native submission counters are terminal observations,
     * not live probes. Their existing measured reset excludes warmup work.
     * Selection records survive the measured reset as setup observations; their
     * submission counts never represent measured replays, tokens or movement.
     */
    static const std::vector<std::string> &benchmarkPerfStatFilters()
    {
        static const std::vector<std::string> filters{
            "kernel",
            "memory",
            "immutable_lookup",
            "ngram_lookup",
            "immutable_lookup_setup.admitted_owner",
            "moe_overlay",
            "moe_overlay_controller",
            "moe_placement.routed_expert_weight_selection",
            "moe_rebalance",
            "mtp.device_generation_terminal_depth_policy_state",
            "mtp.depth_transaction_trace.initial",
            "mtp.depth_transaction_trace.record",
            "mtp.depth_transaction_trace.final",
            "mtp.depth_transaction_trace.mtp2_pav",
            "mtp.depth_transaction_trace.cpu_mtp2_conf",
            "mtp.output_tokens",
            "mtp.grouped_outcome_host_state_publications",
            "tp_allreduce_bom",
            "tp_allreduce_runtime",
            "tp_allreduce_small_gpu",
            "forward_graph",
            "stage_gpu",
            "transfer"};
        return filters;
    }

    static const char *perfStatKindToString(PerfStatRecord::Kind kind)
    {
        switch (kind)
        {
        case PerfStatRecord::Kind::Counter:
            return "counter";
        case PerfStatRecord::Kind::Timer:
            return "timer";
        }
        return "unknown";
    }

    static nlohmann::json perfStatRecordToJson(const PerfStatRecord &record)
    {
        const double total_ms = static_cast<double>(record.total_ns) / 1.0e6;
        const double avg_us = record.count > 0
                                  ? (static_cast<double>(record.total_ns) /
                                     static_cast<double>(record.count)) /
                                        1.0e3
                                  : 0.0;
        const double min_us = static_cast<double>(record.min_ns) / 1.0e3;
        const double max_us = static_cast<double>(record.max_ns) / 1.0e3;

        return nlohmann::json{
            {"kind", perfStatKindToString(record.kind)},
            {"domain", record.domain},
            {"name", record.name},
            {"phase", record.phase},
            {"device", record.device},
            {"tags", record.tags},
            {"count", record.count},
            {"value", record.value},
            {"total_ns", record.total_ns},
            {"total_ms", total_ms},
            {"avg_us", avg_us},
            {"min_us", min_us},
            {"max_us", max_us},
            {"sequence_word_count", record.sequence_word_count},
            {"sequence_digest_lo", record.sequence_digest_lo},
            {"sequence_digest_hi", record.sequence_digest_hi},
            {"sequence_minimum_words", record.sequence_minimum_words},
            {"sequence_maximum_words", record.sequence_maximum_words}};
    }

    /**
     * @brief Copy only exact existing arithmetic families before measured counters reset.
     * @return Result-owned records from the passive host collector; no backend probe or transfer.
     * @details The ledger may include retained process setup as well as warmup.
     * Qualified collector filters also match dotted descendants, so exact
     * domain/name matching below prevents an unrelated neighboring family from
     * becoming arithmetic evidence. Disabled collection returns an explicit
     * observed-but-empty snapshot, even if stale collector storage still exists.
     */
    static BenchmarkSetupArithmeticObservation benchmarkSetupArithmeticObservation()
    {
        BenchmarkSetupArithmeticObservation observation;
        observation.observed_before_measurement = true;
        observation.collection_enabled = PerfStatsCollector::isEnabled();
        if (!observation.collection_enabled)
            return observation;

        static const std::vector<PerfStatsCollector::RecordFamily> families{
            // A retained composite submits only at capture/setup; measured
            // graph replays perform no host callback to republish this family.
            {"gdn_output", "normalization_submission"},
            {"kernel", "gdn_projection_route"},
            {"kernel", "hc_up_projection_submissions"},
            // The grouped expert program publishes its selected reader and row
            // geometry when recorded. Replaying the graph does not call the launcher.
            {"kernel", "rocm_grouped_ffn_frontier_calls"},
            {"weight_loading", "gdn_projection_arithmetic_prepared_weight"},
            {"weight_loading", "moe_router_arithmetic_prepared_weight"},
            {"kernel", "cpu_moe_fp16_operand_router_calls"},
            {"kernel", "cpu_moe_grouped_router_calls"},
            {"cuda_moe", "router_fp16_operands"},
            {"cuda_moe", "router_fp16_owned_operands"},
            {"cuda_moe", "router_fp16_grouped_operands"},
            {"kernel", "rocm_moe_router_fp16_operand_calls"},
            {"kernel", "rocm_moe_batch_invariant_prefill_router_calls"},
            {"kernel", "rocm_moe_decode_equivalent_runtime_m_router_calls"},
        };
        std::vector<std::string> filters;
        filters.reserve(families.size());
        for (const auto &family : families)
            filters.push_back(family.domain + "." + family.name);
        for (auto &record : PerfStatsCollector::snapshot(filters))
        {
            if (std::any_of(families.begin(), families.end(),
                    [&](const PerfStatsCollector::RecordFamily &family)
                    { return record.domain == family.domain && record.name == family.name; }))
                observation.records.push_back(std::move(record));
        }
        return observation;
    }

    /**
     * @brief Serialize only the saved result-owned setup/warmup observation.
     * @param observation Value captured before reset, independent of the live collector.
     * @return Separately scoped arithmetic metadata using the canonical PerfStatRecord serializer.
     */
    static nlohmann::json benchmarkSetupArithmeticToJson(
        const BenchmarkSetupArithmeticObservation &observation)
    {
        nlohmann::json records = nlohmann::json::array();
        for (const auto &record : observation.records)
            records.push_back(perfStatRecordToJson(record));
        return nlohmann::json{
            {"schema", "llaminar.benchmark.setup_warmup_arithmetic.v1"},
            {"scope", "retained_process_setup_and_warmup_before_measured_reset"},
            {"count_semantics", "host_recording_or_submission_observations_not_graph_replays_or_tokens"},
            {"observed_before_measurement", observation.observed_before_measurement},
            {"collection_enabled", observation.collection_enabled},
            {"records", std::move(records)},
        };
    }

    /**
     * @return Only existing completed lookup producer records; names, units,
     * identities and ordered evidence remain unchanged. Submission metadata and
     * timers cannot masquerade as completed cache/traffic observations.
     */
    static std::vector<PerfStatRecord> benchmarkLookupTerminalRecords()
    {
        auto records = PerfStatsCollector::snapshot({"immutable_lookup", "ngram_lookup"});
        std::erase_if(records, [](const auto &record) {
            if (!PerfStatsCollector::isDomainEnabled(record.domain) ||
                record.kind != PerfStatRecord::Kind::Counter) return true;
            const auto authority = record.tags.find("authority");
            if (record.phase == qwen4exp::kFixedHeadPipelineTerminalPhase && record.domain == "immutable_lookup" &&
                authority != record.tags.end() && authority->second == "pipeline_generation_terminal")
            {
                const auto& names=qwen4exp::kFixedHeadPipelineTerminalMetrics;
                return std::find(names.begin(),names.end(),record.name)==names.end();
            }
            if (record.phase != "generation_terminal") return true;
            if (record.domain == "immutable_lookup") return false;
            return record.domain != "ngram_lookup" || authority == record.tags.end() ||
                authority->second != "completed_local_hot_terminal";
        });
        return records;
    }

    /** @return Source-window-preserving raw host observations, with no counter subtraction. */
    static nlohmann::json benchmarkLookupTerminalToJson(const BenchmarkLookupTerminalBracket &bracket)
    {
        const auto records = [](const auto &input) {
            auto output = nlohmann::json::array();
            for (const auto &record : input) output.push_back(perfStatRecordToJson(record));
            return output;
        };
        return {{"schema", "llaminar.benchmark.lookup-terminal-bracket.v1"},
            {"collection_enabled", bracket.collection_enabled},
            {"scope", "host_request_boundaries_native_windows_unchanged"},
            {"counter_delta_inferred", false},
            {"before_request", records(bracket.before_request)},
            {"after_request", records(bracket.after_request)}};
    }

    static nlohmann::json benchmarkPerfStatsToJson()
    {
        const auto &filters = benchmarkPerfStatFilters();
        const auto records = PerfStatsCollector::snapshot(filters);

        nlohmann::json records_json = nlohmann::json::array();
        for (const auto &record : records)
        {
            if (record.domain == "mtp" && record.name.starts_with("grouped_outcome_host_state_publications") &&
                record.name != "grouped_outcome_host_state_publications")
                continue;
            if (record.domain == "mtp" && record.name.starts_with("output_tokens."))
                continue;
            if (record.domain == "mtp" &&
                record.name.starts_with("depth_transaction_trace.") &&
                record.name != "depth_transaction_trace.initial" &&
                record.name != "depth_transaction_trace.record" &&
                record.name != "depth_transaction_trace.final" &&
                record.name != "depth_transaction_trace.mtp2_pav" &&
                record.name != "depth_transaction_trace.cpu_mtp2_conf")
                continue;
            records_json.push_back(perfStatRecordToJson(record));
        }

        return nlohmann::json{
            {"schema", "llaminar.perf_stats.v1"},
            {"enabled", PerfStatsCollector::isEnabled()},
            {"filters", filters},
            {"records", std::move(records_json)}};
    }

    /**
     * @brief Snapshot completed Dynamic work from the sole runtime authority.
     *
     * The runner projects host- or device-owned operational totals without a
     * GPU event wait, stream synchronization, or host placement mirror. The
     * optional PerfStats ledger is deliberately not consulted: disabling or
     * filtering telemetry cannot change benchmark movement attribution.
     */
    static MoEOptimizationMovementTotals
    completedDynamicMovementSnapshot(const IInferenceRunner *runner)
    {
        return runner
                   ? runner->moeOptimizationStatus().completed_movement
                   : MoEOptimizationMovementTotals{};
    }

    /** Return a saturating delta across a measurement interval. */
    static std::uint64_t monotonicDelta(
        std::uint64_t before,
        std::uint64_t after) noexcept
    {
        return after >= before ? after - before : 0u;
    }

    /**
     * @brief Publish only movement completed during one measured request.
     *
     * PerfStats is cumulative after the post-warmup reset. Taking an explicit
     * boundary delta prevents later benchmark iterations from double-counting
     * every transaction completed by earlier requests.
     */
    static void captureCompletedDynamicMovement(
        BenchmarkIterationResult *iteration,
        const MoEOptimizationMovementTotals &before,
        const IInferenceRunner *runner)
    {
        if (!iteration)
            return;
        const auto after = completedDynamicMovementSnapshot(runner);
        iteration->dynamic_movement_transactions =
            monotonicDelta(before.transactions, after.transactions);
        iteration->dynamic_movement_commands =
            monotonicDelta(before.commands, after.commands);
        iteration->dynamic_physical_bytes =
            monotonicDelta(before.physical_bytes, after.physical_bytes);
        iteration->dynamic_promotions =
            monotonicDelta(before.promotions, after.promotions);
        iteration->dynamic_demotions =
            monotonicDelta(before.demotions, after.demotions);
        iteration->dynamic_same_priority_moves = monotonicDelta(
            before.same_priority_moves, after.same_priority_moves);
    }

    /** @return JSON representation of one latency distribution summary. */
    static nlohmann::json benchmarkLatencySummaryToJson(
        const BenchmarkLatencySummary &summary)
    {
        return nlohmann::json{
            {"mean", summary.mean_ms},
            {"p50", summary.p50_ms},
            {"p90", summary.p90_ms},
            {"p99", summary.p99_ms},
            {"max", summary.max_ms},
            {"samples", summary.samples}};
    }

    /** @return JSON representation of one measured adaptive-policy request. */
    static nlohmann::json benchmarkIterationToJson(
        const BenchmarkIterationResult &iteration)
    {
        nlohmann::json tpot_json = benchmarkLatencySummaryToJson(iteration.tpot_ms);
        tpot_json["by_request"] = iteration.tpot_by_request_ms;

        nlohmann::json result{
            {"iteration", iteration.iteration},
            {"tokens", {{"prefill", iteration.prefill_tokens},
                        {"decode", iteration.decode_tokens},
                        {"decode_after_prefill",
                         iteration.decode_after_prefill_tokens}}},
            {"timing_ms", {{"prefill", iteration.prefill_time_ms},
                           {"decode", iteration.decode_time_ms}}},
            {"throughput_tokens_per_sec",
             {{"prefill", iteration.prefill_tokens_per_sec},
              {"decode", iteration.decode_tokens_per_sec},
              {"decode_after_prefill",
               iteration.decode_after_prefill_tokens_per_sec}}},
            {"inter_token_latency_ms",
             benchmarkLatencySummaryToJson(iteration.inter_token_latency_ms)},
            {"tpot_ms", std::move(tpot_json)},
            {"generated_token_ids", iteration.generated_token_ids},
            {"generated_token_ids_by_request",
             iteration.generated_token_ids_by_request},
            {"moe_runtime_movement_epoch_start",
             iteration.moe_runtime_movement_epoch_start},
            {"moe_runtime_movement_epoch",
             iteration.moe_runtime_movement_epoch},
            {"completed_dynamic_movement",
             {{"transactions", iteration.dynamic_movement_transactions},
              {"commands", iteration.dynamic_movement_commands},
              {"physical_bytes", iteration.dynamic_physical_bytes},
              {"promotions", iteration.dynamic_promotions},
              {"demotions", iteration.dynamic_demotions},
              {"same_priority_moves",
               iteration.dynamic_same_priority_moves}}},
            {"mtp",
             {{"draft_steps", iteration.mtp_draft_steps},
              {"accepted_tokens", iteration.mtp_accepted_tokens},
              {"rejected_tokens", iteration.mtp_rejected_tokens},
              {"verifier_runs", iteration.mtp_verifier_runs},
              {"verifier_token_count", iteration.mtp_verifier_token_count},
              {"acceptance_rate",
               mtpTokenAcceptanceRate(
                   iteration.mtp_accepted_tokens,
                   iteration.mtp_draft_steps)}}}};
        result["lookup_terminal_observation"] = benchmarkLookupTerminalToJson(iteration.lookup_terminal);
        result["decode_windows"] = nlohmann::json::array();
        for (const auto &window : iteration.decode_windows)
        {
            result["decode_windows"].push_back(
                {{"start_token", window.start_token},
                 {"token_count", window.token_count},
                 {"time_ms", window.time_ms},
                 {"tokens_per_sec", window.tokens_per_sec}});
        }
        return result;
    }

    /** Partition existing per-token samples without instrumenting inference. */
    static void appendDecodeWindows(
        BenchmarkIterationResult *iteration,
        const std::vector<double> &latencies_ms,
        int requested_window_size)
    {
        if (!iteration || latencies_ms.empty())
            return;
        const std::size_t window_size = static_cast<std::size_t>(
            std::max(1, requested_window_size));
        for (std::size_t begin = 0u; begin < latencies_ms.size();
             begin += window_size)
        {
            const std::size_t end = std::min(
                latencies_ms.size(), begin + window_size);
            const double elapsed_ms = std::accumulate(
                latencies_ms.begin() + static_cast<std::ptrdiff_t>(begin),
                latencies_ms.begin() + static_cast<std::ptrdiff_t>(end),
                0.0);
            const int count = static_cast<int>(end - begin);
            iteration->decode_windows.push_back(
                BenchmarkDecodeWindowResult{
                    .start_token = static_cast<int>(begin),
                    .token_count = count,
                    .time_ms = elapsed_ms,
                    .tokens_per_sec =
                        elapsed_ms > 0.0
                            ? (static_cast<double>(count) * 1000.0) /
                                  elapsed_ms
                            : 0.0,
                });
        }
    }

    static double meanLatencyMs(const std::vector<double> &samples)
    {
        if (samples.empty())
            return 0.0;
        return std::accumulate(samples.begin(), samples.end(), 0.0) /
               static_cast<double>(samples.size());
    }

    static double percentileLatencyMs(std::vector<double> samples, double quantile)
    {
        if (samples.empty())
            return 0.0;
        if (samples.size() == 1)
            return samples.front();

        quantile = std::clamp(quantile, 0.0, 1.0);
        std::sort(samples.begin(), samples.end());

        const double position = quantile * static_cast<double>(samples.size() - 1);
        const auto lower_index = static_cast<size_t>(position);
        const size_t upper_index = std::min(lower_index + 1, samples.size() - 1);
        const double fraction = position - static_cast<double>(lower_index);
        return samples[lower_index] +
               (samples[upper_index] - samples[lower_index]) * fraction;
    }

    static BenchmarkLatencySummary summarizeLatencyMs(const std::vector<double> &samples)
    {
        BenchmarkLatencySummary summary;
        if (samples.empty())
            return summary;
        summary.mean_ms = meanLatencyMs(samples);
        summary.p50_ms = percentileLatencyMs(samples, 0.50);
        summary.p90_ms = percentileLatencyMs(samples, 0.90);
        summary.p99_ms = percentileLatencyMs(samples, 0.99);
        summary.max_ms = *std::max_element(samples.begin(), samples.end());
        summary.samples = samples.size();
        return summary;
    }

    /**
     * @brief Merge one measured benchmark request into the benchmark-level MTP view.
     *
     * MTP counters are reset by OrchestrationRunner::clearCache(), and benchmark
     * mode intentionally runs several independent measured requests after warmup.
     * This helper makes the reported JSON/table counters match the same measured
     * window as the averaged decode throughput while keeping the latest runtime
     * identity fields (position, depth, device state) for diagnostics.
     */
    static void accumulateMeasuredMTPState(
        PrefixRuntimeStateSnapshot *aggregate,
        const PrefixRuntimeStateSnapshot &sample)
    {
        if (!aggregate)
            return;

        const PrefixRuntimeStateSnapshot previous = *aggregate;
        *aggregate = sample;

        aggregate->mtp_draft_steps = previous.mtp_draft_steps + sample.mtp_draft_steps;
        aggregate->mtp_accepted_tokens =
            previous.mtp_accepted_tokens + sample.mtp_accepted_tokens;
        aggregate->mtp_rejected_tokens =
            previous.mtp_rejected_tokens + sample.mtp_rejected_tokens;
        aggregate->mtp_rollbacks = previous.mtp_rollbacks + sample.mtp_rollbacks;
        aggregate->mtp_bypasses = previous.mtp_bypasses + sample.mtp_bypasses;
        aggregate->mtp_verifier_runs =
            previous.mtp_verifier_runs + sample.mtp_verifier_runs;
        aggregate->mtp_verifier_token_count =
            previous.mtp_verifier_token_count + sample.mtp_verifier_token_count;
        aggregate->mtp_stochastic_accept_tests =
            previous.mtp_stochastic_accept_tests + sample.mtp_stochastic_accept_tests;
        aggregate->mtp_stochastic_accepts =
            previous.mtp_stochastic_accepts + sample.mtp_stochastic_accepts;
        aggregate->mtp_stochastic_residual_samples =
            previous.mtp_stochastic_residual_samples + sample.mtp_stochastic_residual_samples;
        aggregate->mtp_stochastic_terminal_samples =
            previous.mtp_stochastic_terminal_samples + sample.mtp_stochastic_terminal_samples;
        aggregate->mtp_transaction_commits =
            previous.mtp_transaction_commits + sample.mtp_transaction_commits;
        aggregate->mtp_transaction_rollbacks =
            previous.mtp_transaction_rollbacks + sample.mtp_transaction_rollbacks;
        aggregate->mtp_transaction_validation_failures =
            previous.mtp_transaction_validation_failures +
            sample.mtp_transaction_validation_failures;
        aggregate->mtp_unsafe_verifier_state_rejections =
            previous.mtp_unsafe_verifier_state_rejections +
            sample.mtp_unsafe_verifier_state_rejections;
        aggregate->mtp_depth_policy_windows =
            previous.mtp_depth_policy_windows + sample.mtp_depth_policy_windows;
        aggregate->mtp_depth_policy_updates =
            previous.mtp_depth_policy_updates + sample.mtp_depth_policy_updates;
        aggregate->mtp_depth_policy_promotions =
            previous.mtp_depth_policy_promotions + sample.mtp_depth_policy_promotions;
        aggregate->mtp_depth_policy_demotions =
            previous.mtp_depth_policy_demotions + sample.mtp_depth_policy_demotions;
        aggregate->mtp_depth_policy_utility_returns = previous.mtp_depth_policy_utility_returns + sample.mtp_depth_policy_utility_returns;
        aggregate->mtp_depth_policy_utility_keeps = previous.mtp_depth_policy_utility_keeps + sample.mtp_depth_policy_utility_keeps;
        aggregate->mtp_depth_policy_utility_probes = previous.mtp_depth_policy_utility_probes + sample.mtp_depth_policy_utility_probes;
        aggregate->mtp_depth_policy_observe_recommendations =
            previous.mtp_depth_policy_observe_recommendations +
            sample.mtp_depth_policy_observe_recommendations;

        aggregate->mtp_request.draft_steps =
            previous.mtp_request.draft_steps + sample.mtp_request.draft_steps;
        aggregate->mtp_request.accepted_tokens =
            previous.mtp_request.accepted_tokens + sample.mtp_request.accepted_tokens;
        aggregate->mtp_request.rejected_tokens =
            previous.mtp_request.rejected_tokens + sample.mtp_request.rejected_tokens;
        aggregate->mtp_request.rollbacks =
            previous.mtp_request.rollbacks + sample.mtp_request.rollbacks;
        aggregate->mtp_request.depth_policy_updates =
            previous.mtp_request.depth_policy_updates +
            sample.mtp_request.depth_policy_updates;
        aggregate->mtp_request.stochastic_accept_tests =
            previous.mtp_request.stochastic_accept_tests +
            sample.mtp_request.stochastic_accept_tests;
        aggregate->mtp_request.stochastic_accepts =
            previous.mtp_request.stochastic_accepts + sample.mtp_request.stochastic_accepts;
        aggregate->mtp_request.stochastic_residual_samples =
            previous.mtp_request.stochastic_residual_samples +
            sample.mtp_request.stochastic_residual_samples;
        aggregate->mtp_request.stochastic_terminal_samples =
            previous.mtp_request.stochastic_terminal_samples +
            sample.mtp_request.stochastic_terminal_samples;
        aggregate->mtp_request.acceptance_rate =
            mtpTokenAcceptanceRate(aggregate->mtp_request.accepted_tokens,
                                   aggregate->mtp_request.draft_steps);
        aggregate->mtp_request.stochastic_acceptance_rate =
            aggregate->mtp_request.stochastic_accept_tests > 0
                ? static_cast<double>(aggregate->mtp_request.stochastic_accepts) /
                      static_cast<double>(aggregate->mtp_request.stochastic_accept_tests)
                : 0.0;
    }

    std::string benchmarkResultToJsonString(
        const BenchmarkResult &result,
        const OrchestrationConfig *config,
        const OrchestrationConfig *launch_config)
    {
        const auto &state = result.prefix_state;

        nlohmann::json doc{
            {"schema", "llaminar.benchmark.v1"},
            {"success", result.success},
            {"failure_reason", result.failure_reason},
            {"prefill_success", result.prefill_success},
            {"decode_success", result.decode_success},
            {"measurement_iterations", result.measurement_iterations},
            {"warmup_iterations", result.warmup_iterations},
            {"prompt", {{"source", benchmarkPromptSourceToString(result.prompt_source)},
                        {"bytes", result.prompt_bytes},
                        {"sha256", result.prompt_sha256}}},
            {"tokens", {{"prefill", result.prefill_tokens},
                         {"decode", result.decode_tokens},
                         {"decode_after_prefill",
                          result.decode_after_prefill_tokens},
                         {"total", result.prefill_tokens + result.decode_tokens}}},
            {"timing_ms", {{"prefill", result.prefill_time_ms},
                            {"decode", result.decode_time_ms},
                            {"total", result.total_time_ms}}},
            {"throughput_tokens_per_sec", {{"prefill", result.prefill_tokens_per_sec},
                                            {"decode", result.decode_tokens_per_sec},
                                            {"decode_after_prefill",
                                             result.decode_after_prefill_tokens_per_sec},
                                            {"overall", result.total_time_ms > 0.0
                                                            ? ((result.prefill_tokens + result.decode_tokens) * 1000.0) /
                                                                  result.total_time_ms
                                                            : 0.0}}},
            {"decode_latency_ms", {{"mean", result.decode_latency_mean_ms},
                                    {"p50", result.decode_latency_p50_ms},
                                    {"p90", result.decode_latency_p90_ms},
                                    {"samples", result.decode_token_latencies_ms.size()}}},
            {"inter_token_latency_ms",
             benchmarkLatencySummaryToJson(result.decode_inter_token_latency_ms)},
            {"tpot_ms",
             [&]()
             {
                 nlohmann::json tpot =
                     benchmarkLatencySummaryToJson(result.decode_tpot_ms);
                 tpot["by_request"] = result.decode_tpot_by_request_ms;
                 return tpot;
             }()},
            {"iterations", nlohmann::json::array()},
            {"generated_text_bytes", result.generated_text.size()},
            {"generated_token_ids", result.generated_token_ids},
            {"generated_token_ids_by_request",
             result.generated_token_ids_by_request},
            {"runtime_state", {{"initialized", state.initialized},
                                {"architecture", state.architecture},
                                {"execution_path", state.execution_path},
                                {"primary_device", state.primary_device.toString()},
                                {"current_position", state.current_position},
                                {"session_epoch", state.session_epoch},
                                {"moe_runtime_movement_epoch",
                                 state.moe_runtime_movement_epoch},
                                {"prefill_logits_ready", state.prefill_logits_ready},
                                {"has_hidden", state.has_hidden},
                                {"has_logits", state.has_logits},
                                {"kv_cache_count", state.kv_caches.size()},
                                {"mtp_kv_cache_count", state.mtp_kv_caches.size()},
                                {"gdn_layer_count", state.gdn_layers.size()},
                                {"cached_tokens", state.totalCachedTokens()},
                                {"mtp_cached_tokens", state.totalMTPCachedTokens()}}},
            {"prefix_cache", {{"config_enabled", state.prefix_cache_config_enabled},
                               {"ready", state.prefix_cache_ready},
                               {"bypassed", state.prefix_cache_bypassed},
                               {"bypass_reason", state.prefix_cache_bypass_reason},
                               {"lookups", state.prefix_cache_lookups},
                               {"hits", state.prefix_cache_hits},
                               {"partial_hits", state.prefix_cache_partial_hits},
                               {"misses", state.prefix_cache_misses},
                               {"matched_blocks", state.prefix_cache_matched_blocks},
                               {"matched_tokens", state.prefix_cache_matched_tokens},
                               {"stores", state.prefix_cache_stores},
                               {"inserts", state.prefix_cache_inserts},
                               {"evictions", state.prefix_cache_evictions},
                               {"promotions", state.prefix_cache_promotions},
                               {"disk_hydrations", state.prefix_cache_disk_hydrations},
                               {"terminal_state_hits", state.prefix_cache_terminal_state_hits},
                               {"bypasses", state.prefix_cache_bypasses},
                               {"unsupported_backend_bypasses", state.prefix_cache_unsupported_backend_bypasses},
                               {"fingerprint_bypasses", state.prefix_cache_fingerprint_bypasses},
                               {"terminal_state_bypasses", state.prefix_cache_terminal_state_bypasses},
                               {"ram_bytes", state.prefix_cache_ram_bytes},
                               {"device_bytes", state.prefix_cache_device_bytes},
                               {"disk_bytes", state.prefix_cache_disk_bytes},
                               {"hybrid_state_bytes", state.prefix_cache_hybrid_state_bytes},
                               {"mtp_state_bytes", state.prefix_cache_mtp_state_bytes},
                               {"request", prefixRequestToJson(state.prefix_request)}}},
            {"mtp", {{"config_enabled", state.mtp_config_enabled},
                      {"bypassed", state.mtp_bypassed},
                      {"bypass_reason", state.mtp_bypass_reason},
                      {"draft_steps", state.mtp_draft_steps},
                      {"accepted_tokens", state.mtp_accepted_tokens},
                      {"rejected_tokens", state.mtp_rejected_tokens},
                      {"rollbacks", state.mtp_rollbacks},
                      {"bypasses", state.mtp_bypasses},
                      {"verifier_runs", state.mtp_verifier_runs},
                      {"verifier_token_count", state.mtp_verifier_token_count},
                      {"transaction_commits", state.mtp_transaction_commits},
                      {"transaction_rollbacks", state.mtp_transaction_rollbacks},
                      {"transaction_validation_failures", state.mtp_transaction_validation_failures},
                      {"unsafe_verifier_state_rejections", state.mtp_unsafe_verifier_state_rejections},
                      {"stochastic_accept_tests", state.mtp_stochastic_accept_tests},
                      {"stochastic_accepts", state.mtp_stochastic_accepts},
                      {"stochastic_residual_samples", state.mtp_stochastic_residual_samples},
                      {"stochastic_terminal_samples", state.mtp_stochastic_terminal_samples},
                      {"depth_policy_windows", state.mtp_depth_policy_windows},
                      {"depth_policy_updates", state.mtp_depth_policy_updates},
                      {"depth_policy_promotions", state.mtp_depth_policy_promotions},
                      {"depth_policy_demotions", state.mtp_depth_policy_demotions},
                      {"depth_policy_utility_returns", state.mtp_depth_policy_utility_returns},
                      {"depth_policy_utility_keeps", state.mtp_depth_policy_utility_keeps},
                      {"depth_policy_utility_probes", state.mtp_depth_policy_utility_probes},
                      {"depth_policy_observe_recommendations", state.mtp_depth_policy_observe_recommendations},
                      {"current_depth", state.mtp_current_depth},
                      {"min_depth", state.mtp_min_depth},
                      {"max_depth", state.mtp_max_depth},
                      {"acceptance_rate", mtpTokenAcceptanceRate(
                                              state.mtp_accepted_tokens,
                                              state.mtp_draft_steps)},
                      {"request", mtpRequestToJson(state.mtp_request)}}},
            {"prefill_chunks", {{"schedules", state.prefill_chunk_schedules},
                                 {"successful_schedules", state.prefill_chunk_successful_schedules},
                                 {"chunks", state.prefill_chunks},
                                 {"real_tokens", state.prefill_chunk_real_tokens},
                                 {"padded_tokens", state.prefill_chunk_padded_tokens},
                                 {"failures", state.prefill_chunk_failures}}},
            {"prefill_graphs", prefillGraphSummaryToJson(state)},
            {"setup_warmup_arithmetic", benchmarkSetupArithmeticToJson(result.setup_warmup_arithmetic)},
            {"perf_stats", benchmarkPerfStatsToJson()},
        };

        for (const auto &iteration : result.iterations)
            doc["iterations"].push_back(
                benchmarkIterationToJson(iteration));

        if (!result.prompt_token_ids.empty())
            doc["prompt"]["token_ids"] = result.prompt_token_ids;
        if (!result.prompt_file_path.empty())
            doc["prompt"]["file_path"] = result.prompt_file_path;

        if (launch_config)
            doc["launch_configuration"] = nlohmann::json::parse(serializeOrchestrationConfig(*launch_config));

        if (config)
        {
            // The original runner-resolved owner is serialized verbatim; this
            // evidence never reconstructs placement from benchmark arguments.
            doc["runtime_configuration"] = nlohmann::json::parse(serializeOrchestrationConfig(*config));
            nlohmann::json config_json{
                {"benchmark_mode", config->benchmark_mode},
                {"n_predict", config->n_predict},
                {"prefix_cache_enabled", config->prefix_cache.enabled},
                {"mtp_enabled", config->mtp.enabled},
                {"mtp_draft_tokens", config->mtp.draft_tokens},
                {"mtp_graph_capacity_draft_tokens",
                 config->mtp.graph_capacity_draft_tokens},
                {"parallel", config->parallel},
                {"mtp_verify_mode", mtpVerifyModeToString(config->mtp.verify_mode)},
                {"mtp_depth_policy", mtpDepthPolicyModeToString(config->mtp.depth_policy.mode)},
                {"mtp_min_draft_tokens", config->mtp.depth_policy.min_depth},
                {"mtp_max_draft_tokens", config->mtp.depth_policy.max_depth},
                {"mtp_initial_draft_tokens", config->mtp.depth_policy.initial_depth},
                {"mtp_depth_window", config->mtp.depth_policy.window_size},
                {"mtp_depth_generated_policy", config->mtp.depth_policy.use_generated_policy},
                {"mtp_depth_defaults_profile", mtpDepthDefaultsProfileToString(config->mtp.depth_defaults_profile)},
                {"mtp_depth_demote_zero_accept", resolveMTPZeroAcceptDemotionRate(config->mtp)},
                {"mtp_depth_demote_zero_accept_source",
                 config->mtp.depth_policy.demote_zero_accept_rate ? "explicit" : "hardware_default"},
                {"mtp_depth_promote_windows",
                 config->mtp.depth_policy.promote_consecutive_windows},
                {"sampling",
                 {{"temperature", config->temperature},
                  {"top_k", config->top_k},
                  {"top_p", config->top_p},
                  {"seed", config->seed}}},
            };
            if (!config->model_path.empty())
                config_json["model_path"] = config->model_path;
            if (!config->benchmark_json_output_path.empty())
                config_json["benchmark_json_output_path"] = config->benchmark_json_output_path;
            if (config->device_for_this_rank)
                config_json["device"] = config->device_for_this_rank->toString();
            doc["config"] = std::move(config_json);
        }

        return doc.dump(2);
    }

    static std::string formatByteCount(uint64_t bytes)
    {
        constexpr double kib = 1024.0;
        constexpr double mib = 1024.0 * kib;
        constexpr double gib = 1024.0 * mib;

        std::ostringstream oss;
        if (bytes >= static_cast<uint64_t>(gib))
        {
            oss << std::fixed << std::setprecision(2) << (bytes / gib) << " GiB";
        }
        else if (bytes >= static_cast<uint64_t>(mib))
        {
            oss << std::fixed << std::setprecision(2) << (bytes / mib) << " MiB";
        }
        else if (bytes >= static_cast<uint64_t>(kib))
        {
            oss << std::fixed << std::setprecision(2) << (bytes / kib) << " KiB";
        }
        else
        {
            oss << bytes << " B";
        }
        return oss.str();
    }

    namespace
    {
        /**
         * @brief Return the stable built-in benchmark corpus.
         *
         * This text is intentionally centralized beside prompt resolution so an
         * omitted prompt has exactly one byte representation and one SHA-256.
         */
        std::string builtInBenchmarkPrompt()
        {
            return "The following is a comprehensive analysis of machine learning systems "
                   "and their applications in modern computing environments. "
                   "We will explore the fundamental concepts, examine practical implementations, "
                   "and discuss the future directions of this rapidly evolving field. "
                   "Machine learning has transformed how we approach problem-solving across "
                   "numerous domains, from natural language processing to computer vision, "
                   "from autonomous vehicles to medical diagnosis. "
                   "The key to understanding these systems lies in grasping the underlying "
                   "mathematical foundations while also appreciating the engineering challenges "
                   "involved in deploying them at scale. "
                   "Let us begin our exploration with an overview of the main paradigms: "
                   "supervised learning, unsupervised learning, and reinforcement learning. "
                   "Each of these approaches has its own strengths and is suited to different "
                   "types of problems. In supervised learning, we train models using labeled data, "
                   "where the correct output is known for each input example. "
                   "This approach is particularly effective for classification and regression tasks. "
                   "Unsupervised learning, on the other hand, deals with finding patterns in data "
                   "without explicit labels. Clustering, dimensionality reduction, and anomaly detection "
                   "are common applications. Reinforcement learning takes a different approach, "
                   "where agents learn optimal behaviors through interaction with an environment, "
                   "receiving rewards or penalties based on their actions. "
                   "Deep learning, a subset of machine learning, has revolutionized the field "
                   "by enabling the training of neural networks with many layers. "
                   "These deep neural networks can learn hierarchical representations of data, "
                   "automatically extracting features at multiple levels of abstraction. "
                   "Convolutional neural networks have become the standard for image processing, "
                   "while recurrent neural networks and transformers excel at sequential data. "
                   "The transformer architecture, introduced in 2017, has become particularly influential, "
                   "forming the basis for large language models like GPT, BERT, and LLaMA. "
                   "These models are trained on vast amounts of text data and can perform "
                   "a wide range of natural language tasks with impressive accuracy. "
                   "The training process involves optimizing millions or billions of parameters "
                   "using gradient descent and backpropagation algorithms. "
                   "Modern training infrastructure relies on specialized hardware like GPUs and TPUs, "
                   "distributed computing frameworks, and sophisticated optimization techniques. "
                   "Transfer learning has emerged as a powerful paradigm, allowing models "
                   "pre-trained on large datasets to be fine-tuned for specific tasks "
                   "with relatively little additional data. This approach has democratized "
                   "access to state-of-the-art AI capabilities for researchers and practitioners "
                   "who may not have the resources to train large models from scratch. "
                   "As we look to the future, several exciting developments are on the horizon. "
                   "Multimodal models that can process text, images, audio, and video together "
                   "are becoming increasingly sophisticated. Federated learning enables "
                   "training on distributed data while preserving privacy. "
                   "Neural architecture search automates the design of optimal network structures. "
                   "And new hardware accelerators promise to make AI more efficient and accessible. "
                   "The ethical implications of these technologies cannot be overlooked. "
                   "Issues of bias, fairness, transparency, and accountability must be addressed "
                   "as AI systems become more prevalent in society. Responsible AI development "
                   "requires collaboration between technologists, policymakers, and the public "
                   "to ensure these powerful tools benefit humanity as a whole.";
        }
    } // namespace

    const char *benchmarkPromptSourceToString(BenchmarkPromptSource source) noexcept
    {
        switch (source)
        {
        case BenchmarkPromptSource::BuiltIn:
            return "built_in";
        case BenchmarkPromptSource::Inline:
            return "inline";
        case BenchmarkPromptSource::File:
            return "file";
        }
        return "unknown";
    }

    ResolvedBenchmarkPrompt resolveBenchmarkPrompt(const OrchestrationConfig &config)
    {
        const bool has_inline_prompt =
            config.prompt_was_explicitly_provided || !config.prompt.empty();
        const bool has_prompt_file =
            config.benchmark_prompt_file_was_provided ||
            !config.benchmark_prompt_file_path.empty();

        if (has_inline_prompt && has_prompt_file)
        {
            throw std::invalid_argument(
                "--prompt and --prompt-file are mutually exclusive benchmark prompt sources");
        }

        ResolvedBenchmarkPrompt resolved;
        if (has_inline_prompt)
        {
            if (config.prompt.empty())
                throw std::invalid_argument("--prompt must not be empty");
            resolved.source = BenchmarkPromptSource::Inline;
            resolved.text = config.prompt;
        }
        else if (has_prompt_file)
        {
            if (config.benchmark_prompt_file_path.empty())
                throw std::invalid_argument("--prompt-file path must not be empty");

            resolved.source = BenchmarkPromptSource::File;
            resolved.file_path = config.benchmark_prompt_file_path;
            std::ifstream input(resolved.file_path, std::ios::binary);
            if (!input)
            {
                throw std::runtime_error(
                    "unable to open benchmark prompt file: " + resolved.file_path);
            }

            resolved.text.assign(
                std::istreambuf_iterator<char>(input),
                std::istreambuf_iterator<char>());
            if (input.bad())
            {
                throw std::runtime_error(
                    "failed while reading benchmark prompt file: " + resolved.file_path);
            }
            if (resolved.text.empty())
            {
                throw std::invalid_argument(
                    "benchmark prompt file is empty: " + resolved.file_path);
            }
        }
        else
        {
            resolved.source = BenchmarkPromptSource::BuiltIn;
            resolved.text = builtInBenchmarkPrompt();
        }

        std::string digest_error;
        const auto digest = sha256BytesHex(resolved.text, &digest_error);
        if (!digest)
        {
            throw std::runtime_error(
                "failed to authenticate benchmark prompt bytes: " + digest_error);
        }
        resolved.sha256 = *digest;
        return resolved;
    }

    BenchmarkRunner::BenchmarkRunner(
        std::shared_ptr<IInferenceRunner> runner,
        std::shared_ptr<ITokenizer> tokenizer)
        : runner_(std::move(runner)), tokenizer_(std::move(tokenizer))
    {
    }

    std::pair<bool, double> BenchmarkRunner::runPrefill(const std::vector<int> &tokens)
    {
        // Request admission resolves the MTP verification/depth policy during
        // prefill. Publish sampling first, as serving does, so the first request
        // and every warmed/reset request use the same immutable sampling law.
        runner_->setDecodeSamplingParams(decode_sampling_params_);
        /*
         * Throughput benchmarks have a fixed `-n` response contract and every
         * decode invocation below deliberately ignores model stop tokens.  That
         * policy must be admitted identically on CPU and GPU: publishing the
         * tokenizer's stop set to the device while only the host ignores it lets
         * a device-owned generation loop terminate early.  The benchmark then
         * attempts a second decode transaction against the already-consumed
         * request admission.
         *
         * An empty request stop set makes `-n` the sole terminal condition for
         * the complete request, including captured MTP verifier/controller
         * execution.  It is published before prefill through the ordinary
         * request-admission path; decode never polls or repairs the policy.
         */
        static const std::vector<int32_t> kFixedLengthBenchmarkStopTokens;
        if (!runner_->configureMTPRequestStopTokens(
                kFixedLengthBenchmarkStopTokens))
        {
            last_failure_reason_ =
                "benchmark runner rejected fixed-length stop policy at request admission";
            return {false, 0.0};
        }

        auto start = std::chrono::high_resolution_clock::now();

        bool success = false;
        const char *const synchronization_phase =
            decode_request_batch_ > 1 ? "request-batched prefill" : "prefill";
        if (decode_request_batch_ > 1)
        {
            const int request_batch = decode_request_batch_;
            if (!runner_->supportsPrefillBatchForBenchmark(request_batch))
            {
                last_failure_reason_ =
                    "this configuration cannot benchmark " + std::to_string(request_batch) +
                    " concurrent prompts (--parallel)";
            }
            else
            {
                /*
                 * Benchmark mode intentionally uses the same prompt for every
                 * logical request. The point of this lane is not prompt mix
                 * realism yet; it is to measure real independent request slots
                 * rather than silently reusing request 0 state.
                 */
                std::vector<std::vector<int>> token_batches(
                    static_cast<size_t>(request_batch), tokens);
                success = runner_->prefillBatchForBenchmark(token_batches);
                if (!success && last_failure_reason_.empty())
                    last_failure_reason_ = "request-batched benchmark prefill failed";
            }

        }
        else
        {
            success = runner_->forward(tokens.data(), tokens.size());
        }

        /*
         * GPU forward() publishes an exact terminal event and returns
         * asynchronously. The benchmark clock must include completed GPU
         * work, while production inference remains free to chain consumers
         * directly from that event. This wait performs no D2H and does not
         * synchronize unrelated streams or the whole device.
         */
        if (success &&
            !runner_->waitForLastInferenceCompletionForBenchmark())
        {
            last_failure_reason_ =
                "prefill benchmark could not observe the durable inference-transaction completion event";
            success = false;
        }

        /*
         * The orchestrated runner synchronizes its participant ranks inside
         * forward().  BenchmarkRunner deliberately owns no second MPI
         * protocol: a second barrier/all-reduce schedule can race the worker
         * command loop and deadlock at request boundaries.
         */
        (void)synchronization_phase;

        auto end = std::chrono::high_resolution_clock::now();
        double time_ms = std::chrono::duration<double, std::milli>(end - start).count();

        return {success, time_ms};
    }

    BenchmarkRunner::DecodeRunResult BenchmarkRunner::runDecode(
        int n_tokens,
        int eos_token_id,
        bool ignore_stop_tokens)
    {
        (void)eos_token_id;
        DecodeRunResult result;
        result.generated_text.reserve(n_tokens * 4); // Pre-allocate ~4 bytes/token to avoid reallocs
        result.generated_token_ids.reserve(static_cast<size_t>(std::max(0, n_tokens)));
        result.token_latencies_ms.reserve(static_cast<size_t>(std::max(0, n_tokens)));
        int tokens_generated = 0;

        /*
         * Host decode-loop timing is opt-in because two clock reads per token
         * are measurable overhead at high decode rates. Use the same explicit
         * timing gate as graph replay profiling; generic JSON/CSV counter
         * export alone must remain passive.
         */
        const bool profile_sampler = KernelProfiler::isEnabled();
        double sampler_total_us = 0.0;
        double inter_step_total_us = 0.0;

        /**
         * Record host work surrounding a production decode transaction.
         *
         * Orchestrated MTP does not pass through the legacy token-by-token
         * sampler below: `decodeStepForBenchmark()` owns proposal, grouped
         * verification, acceptance, and result publication.  Measuring that
         * call boundary therefore captures the real host-visible transaction
         * cost without inserting instrumentation inside captured GPU graphs.
         */
        const auto record_decode_loop_interval =
            [profile_sampler](
                const char *name,
                std::chrono::high_resolution_clock::time_point interval_start,
                PerfStatsCollector::Tags tags = {})
        {
            if (!profile_sampler)
                return;

            const auto interval_end = std::chrono::high_resolution_clock::now();
            const auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         interval_end - interval_start)
                                         .count();
            PerfStatsCollector::recordTimingNs(
                "decode_loop",
                name,
                duration_ns > 0 ? static_cast<uint64_t>(duration_ns) : 0,
                "decode",
                {},
                std::move(tags));
        };

        auto start = std::chrono::high_resolution_clock::now();
        // Track the end of the last forward() call for inter-step measurement
        auto last_forward_end = start;

        if (decode_request_batch_ > 1)
        {
            const int request_batch = decode_request_batch_;

            if (!runner_->supportsDecodeStepBatchForBenchmark(request_batch))
            {
                last_failure_reason_ =
                    "this configuration cannot decode " + std::to_string(request_batch) +
                    " concurrent requests (--parallel)";
                auto end = std::chrono::high_resolution_clock::now();
                result.success = false;
                result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                result.tokens_generated = 0;
                return result;
            }

            /*
             * `n_tokens` is a per-request target. Throughput is reported as
             * aggregate emitted tokens across active slots, while every active
             * slot retains its complete emitted token sequence in
             * `generated_token_ids_by_request` (request 0 also populates
             * `generated_token_ids` / `generated_text` for compact inspection).
             * Time-to-next-visible-emission (ITL) is tracked per request slot
             * without smearing across co-emitted burst tokens or batch width,
             * and separated from per-request TPOT (`wait_ms / k_r`).
             */
            result.generated_token_ids_by_request.resize(static_cast<size_t>(request_batch));
            for (auto &slot_tokens : result.generated_token_ids_by_request)
                slot_tokens.reserve(static_cast<size_t>(std::max(0, n_tokens)));
            std::vector<int> generated_by_request(static_cast<size_t>(request_batch), 0);
            std::vector<bool> complete_by_request(static_cast<size_t>(request_batch), false);
            std::vector<std::chrono::high_resolution_clock::time_point>
                last_visible_emission_by_request(static_cast<size_t>(request_batch), start);
            std::vector<double> elapsed_ms_by_request(static_cast<size_t>(request_batch), 0.0);

            auto all_requests_done = [&]() {
                for (int i = 0; i < request_batch; ++i)
                {
                    if (!complete_by_request[static_cast<size_t>(i)] &&
                        generated_by_request[static_cast<size_t>(i)] < n_tokens)
                    {
                        return false;
                    }
                }
                return true;
            };

            while (!all_requests_done())
            {
                const auto step_start = std::chrono::high_resolution_clock::now();
                int remaining_budget = 0;
                for (int i = 0; i < request_batch; ++i)
                {
                    if (!complete_by_request[static_cast<size_t>(i)])
                    {
                        remaining_budget = std::max(
                            remaining_budget,
                            n_tokens - generated_by_request[static_cast<size_t>(i)]);
                    }
                }

                runner_->setDecodeStepTokenBudget(remaining_budget);
                const auto decode_step_start =
                    profile_sampler ? std::chrono::high_resolution_clock::now()
                                    : std::chrono::high_resolution_clock::time_point{};
                DecodeBatchStepOutput step = runner_->decodeBatchStepForBenchmark(request_batch);
                record_decode_loop_interval(
                    "request_batch_step",
                    decode_step_start,
                    {
                        {"implementation", "orchestrated_decode_step"},
                        {"request_batch", std::to_string(request_batch)},
                    });
                runner_->setDecodeStepTokenBudget(0);

                const bool local_step_ok =
                    step.error.empty() &&
                    static_cast<int>(step.tokens_by_request.size()) == request_batch &&
                    (step.is_complete_by_request.empty() ||
                     static_cast<int>(step.is_complete_by_request.size()) == request_batch);
                if (!local_step_ok)
                {
                    last_failure_reason_ = !step.error.empty()
                                               ? step.error
                                               : "request-batched decode step returned an invalid shape";
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }

                int emitted_this_step = 0;
                std::vector<int> emitted_this_step_by_request(static_cast<size_t>(request_batch), 0);
                for (int request = 0; request < request_batch; ++request)
                {
                    const size_t request_index = static_cast<size_t>(request);
                    if (complete_by_request[request_index])
                        continue;

                    const int remaining = n_tokens - generated_by_request[request_index];
                    const int step_token_count = static_cast<int>(std::min<size_t>(
                        step.tokens_by_request[request_index].size(),
                        static_cast<size_t>(std::max(0, remaining))));

                    int request_emitted = 0;
                    for (int j = 0; j < step_token_count; ++j)
                    {
                        const int32_t token =
                            step.tokens_by_request[request_index][static_cast<size_t>(j)];
                        result.generated_token_ids_by_request[request_index].push_back(token);
                        ++request_emitted;
                        if (request == 0)
                        {
                            result.generated_token_ids.push_back(token);
                            if (!tokenizer_->is_stop_token(token))
                            {
                                result.generated_text += tokenizer_->decode_token(token);
                            }
                        }
                        if (!ignore_stop_tokens && tokenizer_->is_stop_token(token))
                        {
                            complete_by_request[request_index] = true;
                            break;
                        }
                    }

                    emitted_this_step_by_request[request_index] = request_emitted;
                    generated_by_request[request_index] += request_emitted;
                    tokens_generated += request_emitted;
                    emitted_this_step += request_emitted;

                    if (!step.is_complete_by_request.empty() &&
                        step.is_complete_by_request[request_index])
                    {
                        complete_by_request[request_index] = true;
                    }
                    if (generated_by_request[request_index] >= n_tokens)
                    {
                        complete_by_request[request_index] = true;
                    }
                }

                if (emitted_this_step <= 0 && !all_requests_done())
                {
                    last_failure_reason_ = "request-batched decode step produced no tokens";
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }

                const auto maintenance_start =
                    profile_sampler ? std::chrono::high_resolution_clock::now()
                                    : std::chrono::high_resolution_clock::time_point{};
                const bool maintenance_success =
                    runner_->maybeApplyDecodeBoundaryMaintenance(
                        static_cast<uint64_t>(emitted_this_step));
                record_decode_loop_interval(
                    "request_batch_maintenance",
                    maintenance_start,
                    {
                        {"implementation", "decode_boundary_maintenance"},
                        {"request_batch", std::to_string(request_batch)},
                    });
                if (!maintenance_success)
                {
                    last_failure_reason_ = "request-batched decode maintenance failed";
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }

                if (emitted_this_step > 0)
                {
                    const auto step_end = std::chrono::high_resolution_clock::now();
                    const double step_elapsed_ms =
                        std::chrono::duration<double, std::milli>(step_end - step_start).count();
                    const double per_token_ms =
                        step_elapsed_ms / static_cast<double>(emitted_this_step);
                    result.token_latencies_ms.insert(
                        result.token_latencies_ms.end(),
                        static_cast<size_t>(emitted_this_step),
                        per_token_ms);

                    // Record time-to-next-visible-emission (ITL) once per active
                    // emitting slot without smearing across burst tokens or batch
                    // width, and record per-request TPOT amortized only over that
                    // slot's own emitted tokens.
                    for (int request = 0; request < request_batch; ++request)
                    {
                        const size_t request_index = static_cast<size_t>(request);
                        const int slot_emitted = emitted_this_step_by_request[request_index];
                        if (slot_emitted <= 0)
                            continue;
                        const double wait_ms =
                            std::chrono::duration<double, std::milli>(
                                step_end - last_visible_emission_by_request[request_index])
                                .count();
                        last_visible_emission_by_request[request_index] = step_end;
                        elapsed_ms_by_request[request_index] += wait_ms;
                        result.inter_token_latencies_ms.push_back(wait_ms);
                        result.tpot_samples_ms.insert(
                            result.tpot_samples_ms.end(),
                            static_cast<size_t>(slot_emitted),
                            wait_ms / static_cast<double>(slot_emitted));
                    }
                }
            }

            result.tpot_by_request_ms.resize(static_cast<size_t>(request_batch), 0.0);
            for (int request = 0; request < request_batch; ++request)
            {
                const size_t request_index = static_cast<size_t>(request);
                if (generated_by_request[request_index] > 0)
                {
                    result.tpot_by_request_ms[request_index] =
                        elapsed_ms_by_request[request_index] /
                        static_cast<double>(generated_by_request[request_index]);
                }
            }

            auto end = std::chrono::high_resolution_clock::now();
            result.success = true;
            result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
            result.tokens_generated = tokens_generated;
            return result;
        }

        if (runner_->supportsDecodeStep())
        {
            auto last_visible_emission = start;
            double total_visible_elapsed_ms = 0.0;
            while (tokens_generated < n_tokens)
            {
                const auto step_start = std::chrono::high_resolution_clock::now();
                const int remaining = n_tokens - tokens_generated;
                runner_->setDecodeStepBudget(DecodeStepBudget::hardLimit(remaining));
                const auto decode_step_start =
                    profile_sampler ? std::chrono::high_resolution_clock::now()
                                    : std::chrono::high_resolution_clock::time_point{};
                DecodeStepOutput step = runner_->decodeStepForBenchmark();
                record_decode_loop_interval(
                    "orchestrated_step",
                    decode_step_start,
                    {
                        {"implementation", "orchestrated_decode_step"},
                        {"request_batch", "1"},
                    });
                runner_->setDecodeStepTokenBudget(0);

                if (!step.error.empty())
                {
                    last_failure_reason_ = step.error.empty() ? "decode step failed" : step.error;
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }

                const int step_token_count = static_cast<int>(std::min<size_t>(
                    step.tokens.size(), static_cast<size_t>(remaining)));

                if (step_token_count <= 0)
                {
                    auto end = std::chrono::high_resolution_clock::now();
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    result.generated_token_ids_by_request = {result.generated_token_ids};
                    result.tpot_by_request_ms = {
                        tokens_generated > 0
                            ? total_visible_elapsed_ms / static_cast<double>(tokens_generated)
                            : 0.0};
                    if (step.is_complete)
                    {
                        result.success = true;
                        return result;
                    }
                    LOG_ERROR("Benchmark decode step produced no tokens");
                    last_failure_reason_ = "decode step produced no tokens";
                    result.success = false;
                    return result;
                }

                int stop_reached = 0;
                int emitted_this_step = 0;
                for (int j = 0; j < step_token_count; ++j)
                {
                    const int32_t token = step.tokens[static_cast<size_t>(j)];
                    result.generated_token_ids.push_back(token);
                    ++emitted_this_step;
                    if (!tokenizer_->is_stop_token(token))
                    {
                        result.generated_text += tokenizer_->decode_token(token);
                    }
                    else if (!ignore_stop_tokens)
                    {
                        stop_reached = 1;
                        break;
                    }
                }

                tokens_generated += emitted_this_step;

                auto record_scalar_step_latency = [&]()
                {
                    if (emitted_this_step <= 0)
                        return;
                    const auto step_end = std::chrono::high_resolution_clock::now();
                    const double step_elapsed_ms =
                        std::chrono::duration<double, std::milli>(step_end - step_start).count();
                    const double per_token_ms =
                        step_elapsed_ms / static_cast<double>(emitted_this_step);
                    result.token_latencies_ms.insert(
                        result.token_latencies_ms.end(),
                        static_cast<size_t>(emitted_this_step),
                        per_token_ms);

                    const double wait_ms =
                        std::chrono::duration<double, std::milli>(
                            step_end - last_visible_emission)
                            .count();
                    last_visible_emission = step_end;
                    total_visible_elapsed_ms += wait_ms;
                    result.inter_token_latencies_ms.push_back(wait_ms);
                    result.tpot_samples_ms.insert(
                        result.tpot_samples_ms.end(),
                        static_cast<size_t>(emitted_this_step),
                        wait_ms / static_cast<double>(emitted_this_step));
                };

                if (stop_reached != 0)
                {
                    record_scalar_step_latency();
                    break;
                }

                const auto maintenance_start =
                    profile_sampler ? std::chrono::high_resolution_clock::now()
                                    : std::chrono::high_resolution_clock::time_point{};
                const bool maintenance_success =
                    runner_->maybeApplyDecodeBoundaryMaintenance(
                        static_cast<uint64_t>(emitted_this_step));
                record_decode_loop_interval(
                    "orchestrated_maintenance",
                    maintenance_start,
                    {
                        {"implementation", "decode_boundary_maintenance"},
                        {"request_batch", "1"},
                    });
                if (!maintenance_success)
                {
                    last_failure_reason_ = "decode maintenance failed";
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }

                record_scalar_step_latency();
            }

            result.generated_token_ids_by_request = {result.generated_token_ids};
            result.tpot_by_request_ms = {
                tokens_generated > 0
                    ? total_visible_elapsed_ms / static_cast<double>(tokens_generated)
                    : 0.0};
            auto end = std::chrono::high_resolution_clock::now();
            result.success = true;
            result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
            result.tokens_generated = tokens_generated;
            return result;
        }

        auto last_visible_emission = start;
        double total_visible_elapsed_ms = 0.0;
        for (int i = 0; i < n_tokens; ++i)
        {
            const auto token_start = std::chrono::high_resolution_clock::now();
            int next_token = -1;

            // The sole benchmark controller samples deterministically.
            auto t0 = profile_sampler ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

            // Try device-side argmax first. CPU-only runners then use the
            // host-logits CPU implementation; GPU runners fail loudly
            // instead of silently paying a D2H logits transfer.
            next_token = runner_->sampleGreedyOnDevice();

            if (next_token < 0)
            {
                if (runner_->primaryDeviceId().is_gpu())
                {
                    LOG_ERROR("GPU device sampling failed at decode step " << i
                                                                            << "; host logits sampling is CPU-only.");
                    last_failure_reason_ =
                        "GPU device sampling failed: host logits sampling is CPU-only";
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }

                // CPU-only host sampling over local logits.
                const float *logit_data = runner_->logits();
                if (!logit_data)
                {
                    LOG_ERROR("CPU host sampling failed at decode step " << i
                                                                         << ": logits() returned nullptr.");
                    last_failure_reason_ = "CPU host sampling failed: logits unavailable";
                    auto end = std::chrono::high_resolution_clock::now();
                    result.success = false;
                    result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                    result.tokens_generated = tokens_generated;
                    return result;
                }
                const int vs = runner_->vocab_size();
                next_token = static_cast<int>(
                    std::distance(logit_data, std::max_element(logit_data, logit_data + vs)));
            }

            if (profile_sampler)
            {
                auto t1 = std::chrono::high_resolution_clock::now();
                sampler_total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            }

            // Collect generated text for verification (but don't print during benchmark)
            if (!tokenizer_->is_stop_token(next_token))
                result.generated_text += tokenizer_->decode_token(next_token);

            // Check for stop token (unless benchmarking throughput)
            if (!ignore_stop_tokens && tokenizer_->is_stop_token(next_token))
            {
                break;
            }

            result.generated_token_ids.push_back(next_token);
            tokens_generated++;

            // Measure inter-step gap: time from last forward() return to this forward() call
            if (profile_sampler && i > 0)
            {
                auto pre_forward = std::chrono::high_resolution_clock::now();
                inter_step_total_us += std::chrono::duration<double, std::micro>(pre_forward - last_forward_end).count();
            }

            // Forward the token through pipeline
            const bool forward_success = runner_->forward(&next_token, 1);

            if (profile_sampler)
                last_forward_end = std::chrono::high_resolution_clock::now();

            if (!forward_success)
            {
                last_failure_reason_ = "decode forward failed";
                auto end = std::chrono::high_resolution_clock::now();
                result.success = false;
                result.time_ms = std::chrono::duration<double, std::milli>(end - start).count();
                result.tokens_generated = tokens_generated;
                return result;
            }

            // Optional per-step callback (e.g., incremental MoE expert rebalancing)
            if (decode_step_cb_)
                decode_step_cb_();

            const auto token_end = std::chrono::high_resolution_clock::now();
            const double token_ms =
                std::chrono::duration<double, std::milli>(token_end - token_start).count();
            const double wait_ms =
                std::chrono::duration<double, std::milli>(token_end - last_visible_emission).count();
            last_visible_emission = token_end;
            total_visible_elapsed_ms += wait_ms;
            result.token_latencies_ms.push_back(token_ms);
            result.inter_token_latencies_ms.push_back(wait_ms);
            result.tpot_samples_ms.push_back(wait_ms);
        }

        result.generated_token_ids_by_request = {result.generated_token_ids};
        result.tpot_by_request_ms = {
            tokens_generated > 0
                ? total_visible_elapsed_ms / static_cast<double>(tokens_generated)
                : 0.0};

        auto end = std::chrono::high_resolution_clock::now();
        double time_ms = std::chrono::duration<double, std::milli>(end - start).count();

        // Accumulate inter-step profiling data across benchmark iterations
        if (profile_sampler && tokens_generated > 0)
        {
            decode_loop_profile_.sampler_total_us += sampler_total_us;
            decode_loop_profile_.inter_step_total_us += inter_step_total_us;
            decode_loop_profile_.decode_tokens += tokens_generated;
            PerfStatsCollector::recordTimingNs(
                "decode_loop",
                "sampler",
                static_cast<uint64_t>(std::max(0.0, sampler_total_us) * 1000.0),
                "decode");
            PerfStatsCollector::recordTimingNs(
                "decode_loop",
                "inter_step",
                static_cast<uint64_t>(std::max(0.0, inter_step_total_us) * 1000.0),
                "decode");

            double avg_us = sampler_total_us / tokens_generated;
            double pct = (sampler_total_us / 1000.0) / time_ms * 100.0;
            LOG_INFO("Sampler profiling: " << std::fixed << std::setprecision(1)
                                           << avg_us << " µs/token avg, "
                                           << sampler_total_us / 1000.0 << " ms total ("
                                           << pct << "% of decode time)");
        }

        result.success = true;
        result.time_ms = time_ms;
        result.tokens_generated = tokens_generated;
        return result;
    }

    PreparedBenchmarkInput BenchmarkRunner::prepareInput(const OrchestrationConfig &config) const
    {
        auto prompt = resolveBenchmarkPrompt(config);
        auto tokens = tokenizer_->encode(prompt.text, /*add_bos=*/false, /*add_eos=*/false);
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("benchmark prompt tokenization is empty or exceeds supported geometry");
        const int vocabulary = runner_->vocab_size();
        if (vocabulary <= 0 || std::any_of(tokens.begin(), tokens.end(), [vocabulary](int token) {
                return token < 0 || token >= vocabulary;
            })) throw std::runtime_error("benchmark prompt tokenization contains an invalid native token ID");
        return PreparedBenchmarkInput(std::move(prompt), std::move(tokens));
    }

    BenchmarkResult BenchmarkRunner::run(const OrchestrationConfig &config)
    {
        return runImpl(config, std::nullopt);
    }

    BenchmarkResult BenchmarkRunner::run(const OrchestrationConfig &config, const PreparedBenchmarkInput &input)
    {
        return runImpl(config, std::cref(input));
    }

    BenchmarkResult BenchmarkRunner::runImpl(const OrchestrationConfig &config,
        std::optional<std::reference_wrapper<const PreparedBenchmarkInput>> prepared_input)
    {
        BenchmarkResult result;
        const int benchmark_iterations =
            std::max(1, debugEnv().runtime_debug.benchmark_iterations);
        const int warmup_iterations =
            std::max(0, debugEnv().runtime_debug.benchmark_warmup_iterations);
        result.measurement_iterations = benchmark_iterations;
        result.warmup_iterations = warmup_iterations;
        last_failure_reason_.clear();
        PrefixRuntimeStateSnapshot measured_mtp_state;
        bool has_measured_mtp_state = false;
        auto capture_and_return = [&]() -> BenchmarkResult
        {
            result.failure_reason = last_failure_reason_;
            result.prefix_state =
                result.success && has_measured_mtp_state
                    ? measured_mtp_state
                    : (runner_ ? runner_->prefixStateProbe() : PrefixRuntimeStateSnapshot{});
            return result;
        };

        if (debugEnv().runtime_debug.mtp_depth_transaction_trace)
        {
            const auto scope = config.benchmark_mode && !config.serve_mode
                ? sampling_math::MTPDepthTransactionTraceScope::BoundedBenchmark
                : sampling_math::MTPDepthTransactionTraceScope::Other;
            // Validate raw declarations, not clamped loop counts: an invalid
            // authored zero-measurement request must not become measure1.
            if (!debugEnv().runtime_debug.benchmark_iteration_overrides_valid ||
                !validMTPDepthTransactionTracePolicy(config.mtp) ||
                !sampling_math::validMTPDepthTransactionTraceScope(scope,
                    debugEnv().runtime_debug.benchmark_warmup_iterations,
                    debugEnv().runtime_debug.benchmark_iterations) ||
                !sampling_math::validMTPDepthTransactionTraceAdmission(
                    sampling_math::DeviceGenerationAdmissionKind::NewRequest,
                    config.parallel, config.n_predict < 0 ? 128 : config.n_predict))
            {
                last_failure_reason_ = "MTP depth-transaction trace requires a fresh scalar bounded benchmark with enabled positive-depth MTP (CPU bypass unsupported), warmup0/measure1, tokens1..256";
                return capture_and_return();
            }
            if (!PerfStatsCollector::isDomainEnabled("mtp"))
            {
                last_failure_reason_ = "MTP depth-transaction trace requires enabled PerfStats collection of the mtp domain";
                return capture_and_return();
            }
        }

        /*
         * Application startup owns all model preparation through the same
         * generic readiness boundary used by serving. BenchmarkRunner must not
         * know which subsystem prepared the model, nor submit hidden workloads
         * whose cost and routing differ from ordinary admitted requests.
         */
        const InferenceReadiness readiness = runner_->inferenceReadiness();
        if (!readiness.ready())
        {
            last_failure_reason_ = readiness.failed()
                                       ? "inference preparation failed"
                                       : "inference runner is not ready";
            if (!readiness.diagnostic.empty())
                last_failure_reason_ += ": " + readiness.diagnostic;
            LOG_ERROR(last_failure_reason_);
            return capture_and_return();
        }

        // Resolve and tokenize once in the sole benchmark controller.
        std::string prompt;
        std::vector<int> tokens;
        int token_count = 0;

        try
        {
            const PreparedBenchmarkInput prepared = prepared_input
                ? prepared_input->get() : prepareInput(config);
            const auto &resolved = prepared.prompt();
            prompt = resolved.text;
            result.prompt_source = resolved.source;
            result.prompt_file_path = resolved.file_path;
            result.prompt_bytes = resolved.text.size();
            result.prompt_sha256 = resolved.sha256;
            tokens = prepared.tokenIds();
            if (prepared_input) result.prompt_token_ids = tokens;
            token_count = static_cast<int>(tokens.size());
            LOG_DEBUG("Benchmark prompt source=" << benchmarkPromptSourceToString(resolved.source)
                      << " bytes=" << resolved.text.size() << " sha256=" << resolved.sha256);
        }
        catch (const std::exception &error)
        {
            last_failure_reason_ =
                std::string("benchmark prompt resolution failed: ") + error.what();
            LOG_ERROR(last_failure_reason_);
            token_count = -1;
        }

        if (token_count <= 0)
        {
            if (last_failure_reason_.empty())
                last_failure_reason_ = "benchmark prompt resolution or tokenization failed";
            return capture_and_return(); // Return empty result on error
        }
        result.prefill_tokens = token_count;

        const bool has_gpu = runner_->primaryDeviceId().is_gpu();

        if (config.max_seq_len > 0 && token_count > config.max_seq_len)
        {
            last_failure_reason_ =
                "benchmark prompt has " + std::to_string(token_count) +
                " tokens but context length is " + std::to_string(config.max_seq_len) +
                "; pass a shorter -p/--prompt or --prompt-file, or increase -c/--context-length";
            LOG_ERROR(last_failure_reason_);
            return capture_and_return();
        }

        // Determine number of decode tokens
        // -1 means "use default" (128 for benchmark)
        // 0 means "skip decode phase"
        // >0 means use that value
        int n_decode = config.n_predict;
        if (n_decode < 0)
        {
            n_decode = 128; // Default for benchmark
        }

        if (config.max_seq_len > 0 && n_decode > 0)
        {
            const int64_t requested_tokens =
                static_cast<int64_t>(token_count) + static_cast<int64_t>(n_decode);
            if (requested_tokens > static_cast<int64_t>(config.max_seq_len))
            {
                last_failure_reason_ =
                    "benchmark request needs " + std::to_string(requested_tokens) +
                    " total tokens (" + std::to_string(token_count) +
                    " prompt + " + std::to_string(n_decode) +
                    " decode) but context length is " + std::to_string(config.max_seq_len) +
                    "; reduce -n/--n-predict, pass a shorter -p/--prompt or --prompt-file, "
                    "or increase -c/--context-length";
                LOG_ERROR(last_failure_reason_);
                return capture_and_return();
            }
        }

        LOG_DEBUG("Benchmark configuration:");
        LOG_DEBUG("  Prefill tokens: " << token_count);
        LOG_DEBUG("  Decode tokens:  " << n_decode);
        LOG_DEBUG("  Warmup runs:    " << warmup_iterations);
        LOG_DEBUG("  Benchmark runs: " << benchmark_iterations);
        LOG_DEBUG("");

        // A GPU samples on the device, so its logits need not reach the host. On the CPU this loop
        // reads them only from a runner without decode steps of its own. Any other runner samples by
        // itself, and gets no word here: it then finds a greedy token without the other logits.
        if (has_gpu || !runner_->supportsDecodeStep())
            runner_->setSkipLogitsGatherDecode(has_gpu);

        decode_sampling_params_ = SamplingParams{};
        // Sampling is request intent, independent of whether speculation is
        // enabled. Replacing the serial control with greedy sampling both
        // changes its workload and makes the exported configuration untrue.
        // The production runner owns verification-mode compatibility checks.
        decode_sampling_params_.temperature = config.temperature;
        decode_sampling_params_.top_k = config.top_k;
        decode_sampling_params_.top_p = config.top_p;
        decode_sampling_params_.seed = config.seed >= 0
                                           ? static_cast<unsigned int>(config.seed)
                                           : 42u;
        decode_request_batch_ = std::max(1, config.parallel);
        if (n_decode > 0 && !decode_sampling_params_.is_greedy() &&
            !runner_->supportsDecodeStep())
        {
            // Low-level kernel fixtures expose only the explicit greedy probe
            // below. They cannot certify a stochastic production request by
            // silently taking argmax. Public application adapters implement
            // the complete decode surface for both ordinary and MTP requests.
            last_failure_reason_ =
                "stochastic benchmark sampling requires the production decode-step surface; "
                "this low-level runner only supports an explicit greedy benchmark";
            LOG_ERROR(last_failure_reason_);
            return capture_and_return();
        }

        // ========================================================================
        // Warmup Phase - Run before measurement to warm caches, JIT, etc.
        // ========================================================================
        if (warmup_iterations > 0)
            LOG_INFO("Running warmup...");

        // Suppress GPU stage timeline during warmup — warmup includes one-time costs
        // (weight H2D transfers, buffer allocation, kernel JIT) that inflate overhead
        // numbers and don't reflect steady-state performance.
        runner_->setSuppressTimeline(true);

        // Skip D2H logits gather for GPU prefill. CPU benchmarks keep host logits
        // visible because host-side sampling is the CPU implementation.
        runner_->setSkipLogitsGatherPrefill(has_gpu);

        /*
         * A throughput sample named "prefill" must execute the prompt, not
         * restore an identical prompt archived by graph preparation or the
         * preceding warmup. Request reset deliberately preserves reusable
         * prefix records for serving, so benchmark mode composes that boundary
         * with the distinct administrative purge before every full-prefill
         * submission. Both operations remain outside the measured interval;
         * retained graph topology and prepared weights survive both.
         */
        auto resetForFullPrefill = [&](const char *context) -> bool
        {
            runner_->clear_cache();
            if (runner_->purgePrefixCache())
                return true;

            last_failure_reason_ =
                std::string("benchmark could not purge reusable prefix state before ") +
                (context && *context ? context : "full prefill");
            LOG_ERROR(last_failure_reason_);
            return false;
        };

        auto requirePrefillGraphCapture = [&](const char *context) -> bool
        {
            if (!debugEnv().execution.prefill_graph_required)
                return true;
            const PrefixRuntimeStateSnapshot snapshot =
                runner_ ? runner_->prefixStateProbe() : PrefixRuntimeStateSnapshot{};
            if (prefillGraphProbeShowsCaptureOrReplay(snapshot))
                return true;

            std::ostringstream reason;
            reason << "required prefill graph capture/replay was not observed";
            if (context && *context)
                reason << " after " << context;
            reason << " (" << summarizePrefillGraphProbe(snapshot) << ")";
            last_failure_reason_ = reason.str();
            LOG_ERROR(last_failure_reason_);
            return false;
        };

        auto preparePrefillGraphCapture = [&]() -> bool
        {
            if (!has_gpu)
            {
                if (debugEnv().execution.prefill_graph_required)
                {
                    last_failure_reason_ =
                        "LLAMINAR_PREFILL_GRAPH_REQUIRED=1 but the benchmark runner is CPU-only";
                    LOG_ERROR(last_failure_reason_);
                    return false;
                }
                return true;
            }

            if (!debugEnv().execution.gpu_graphs)
            {
                if (debugEnv().execution.prefill_graph_required)
                {
                    last_failure_reason_ =
                        "LLAMINAR_PREFILL_GRAPH_REQUIRED=1 but GPU graphs are disabled";
                    LOG_ERROR(last_failure_reason_);
                    return false;
                }
                return true;
            }

            const auto graph_is_ready = [&]()
            {
                const PrefixRuntimeStateSnapshot snapshot =
                    runner_->prefixStateProbe();
                return prefillGraphProbeShowsCaptureOrReplay(snapshot);
            };

            const PrefixRuntimeStateSnapshot initial_graph_snapshot =
                runner_->prefixStateProbe();
            if (prefillGraphProbeShowsCaptureOrReplay(initial_graph_snapshot))
            {
                PerfStatsCollector::addCounter(
                    "forward_graph",
                    "prefill_graph_preparation_ready_reuse",
                    1.0,
                    "model_setup",
                    runner_->primaryDeviceId().toString(),
                    {{"hidden_prefill_submissions", "0"}});
                return true;
            }

            LOG_INFO(
                "Preparing retained prefill graph to its first replay-ready state; "
                "current_state="
                << summarizePrefillGraphProbe(initial_graph_snapshot));
            const auto preparation_start =
                std::chrono::steady_clock::now();
            int submissions = 0;
            for (; submissions < kMaxPrefillGraphPreparationSubmissions;
                 ++submissions)
            {
                if (!resetForFullPrefill("prefill graph preparation"))
                    return false;
                auto [graph_warmup_success, graph_warmup_time] = runPrefill(tokens);
                if (!graph_warmup_success)
                {
                    LOG_ERROR(
                        "Prefill graph preparation failed on submission "
                        << (submissions + 1));
                    return false;
                }

                const bool ready = graph_is_ready();
                PerfStatsCollector::recordTimingNs(
                    "forward_graph",
                    "prefill_graph_preparation_submission",
                    static_cast<std::uint64_t>(
                        std::max(0.0, graph_warmup_time) * 1.0e6),
                    "model_setup",
                    runner_->primaryDeviceId().toString(),
                    {{"submission", std::to_string(submissions + 1)},
                     {"ready_after_submission", ready ? "true" : "false"}});

                /*
                 * A backend-neutral probe is available on production runners.
                 * Minimal GPU test doubles may expose no graph inventory when
                 * capture is not mandatory; one ordinary request remains the
                 * complete warmup contract for those callers.
                 */
                const auto snapshot = runner_->prefixStateProbe();
                if (ready ||
                    (snapshot.prefill_graphs.empty() &&
                     !debugEnv().execution.prefill_graph_required))
                {
                    ++submissions;
                    break;
                }
            }

            const auto preparation_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - preparation_start)
                    .count();
            PerfStatsCollector::recordTimingNs(
                "forward_graph",
                "prefill_graph_preparation_total",
                static_cast<std::uint64_t>(
                    std::max<std::int64_t>(0, preparation_ns)),
                "model_setup",
                runner_->primaryDeviceId().toString(),
                {{"submissions", std::to_string(submissions)},
                 {"state_driven", "true"}});
            PerfStatsCollector::addCounter(
                "forward_graph",
                "prefill_graph_preparation_submissions",
                static_cast<double>(submissions),
                "model_setup",
                runner_->primaryDeviceId().toString(),
                {{"maximum",
                  std::to_string(kMaxPrefillGraphPreparationSubmissions)},
                 {"state_driven", "true"}});

            return requirePrefillGraphCapture("prefill graph warmup");
        };

        /*
         * Prefill graph capture clears graph/runtime state as it warms capture
         * buckets. Run it before the decode warmup so post-warmup rebalance sees
         * the histogram from the immediately preceding decode window. Dynamic
         * ExpertOverlay placement uses persistent ticketed residency banks:
         * publishing a new epoch changes immutable ticket data and stable
         * engine bindings, never captured topology or embedded buffer addresses,
         * so maintenance does not invalidate these warmed bucket families.
         */
        if (!preparePrefillGraphCapture())
        {
            return capture_and_return();
        }

        for (int iter = 0; iter < warmup_iterations; ++iter)
        {
            if (!resetForFullPrefill("warmup"))
                return capture_and_return();
            logGPUMemorySnapshot(("before-warmup iter=" + std::to_string(iter + 1)).c_str());

            auto [warmup_prefill_success, warmup_prefill_time] = runPrefill(tokens);
            if (!warmup_prefill_success)
            {
                LOG_ERROR("Warmup prefill failed on iteration " << (iter + 1));
                if (last_failure_reason_.empty())
                    last_failure_reason_ = "warmup prefill failed";
                return capture_and_return();
            }

            if (n_decode > 0)
            {
                int eos_token = tokenizer_->eos_token();
                auto warmup_decode = runDecode(n_decode, eos_token, /*ignore_stop_tokens=*/true);
                if (!warmup_decode.success)
                {
                    LOG_ERROR("Warmup decode failed on iteration " << (iter + 1));
                    if (!last_failure_reason_.empty())
                    {
                        LOG_ERROR("Warmup decode failure reason: "
                                  << last_failure_reason_);
                    }
                    if (last_failure_reason_.empty())
                        last_failure_reason_ = "warmup decode failed";
                    return capture_and_return();
                }
            }
        }

        if (warmup_iterations > 0)
            LOG_INFO("Warmup complete.");
        logGPUMemorySnapshot("after-warmup");

        // Post-warmup callback (e.g., MoE expert rebalancing)
        if (post_warmup_cb_ && n_decode > 0)
        {
            post_warmup_cb_();

            // Re-warm caches after post-warmup work (e.g., MPI expert weight
            // transfers can evict hot data from LLC, causing the first benchmark
            // iteration to measure cold-cache performance).
            LOG_DEBUG("Re-warming caches after post-warmup setup...");
            if (!resetForFullPrefill("post-warmup cache rewarm"))
                return capture_and_return();
            auto [rw_ok, rw_time] = runPrefill(tokens);
            if (rw_ok && n_decode > 0)
            {
                int eos_token = tokenizer_->eos_token();
                (void)runDecode(n_decode, eos_token, /*ignore_stop_tokens=*/true);
            }
            if (!rw_ok)
            {
                if (last_failure_reason_.empty())
                    last_failure_reason_ =
                        "post-warmup cache rewarm prefill failed";
                return capture_and_return();
            }
            if (!preparePrefillGraphCapture())
            {
                return capture_and_return();
            }
        }
        else if (!preparePrefillGraphCapture())
        {
            return capture_and_return();
        }

        PrefixRuntimeStateSnapshot measured_prefill_graph_baseline;
        if (debugEnv().execution.prefill_graph_required)
        {
            measured_prefill_graph_baseline = runner_->prefixStateProbe();
            if (!prefillGraphProbeShowsCaptureOrReplay(
                    measured_prefill_graph_baseline))
            {
                last_failure_reason_ =
                    "required prefill graph was absent immediately before the measured replay";
                LOG_ERROR(last_failure_reason_);
                return capture_and_return();
            }
        }

        LOG_INFO("Running " << benchmark_iterations << " benchmark iterations...");

        // Reset profiling after warmup (only track actual benchmark iterations)
        if (KernelProfiler::isEnabled())
        {
            KernelProfiler::reset();
            KVCacheProfiler::reset();
            CUDAKernelProfiler::reset();
            ROCmKernelProfiler::reset();
        }
        /*
         * Warmup and post-warmup setup are deliberately outside the measured
         * benchmark loop. Keep immutable setup evidence: the memory lifecycle,
         * captured-graph kernel inventory, and collective graph-template bills
         * of materials. TP stage constructors execute while graph families are
         * materialized, so discarding their BOM records here would leave an
         * optimized captured replay with no stage/payload attribution at all.
         *
         * Runtime collective and MoE rebalance records are intentionally not
         * preserved. They must describe only steady-state measured work. Exact
         * ExpertOverlay capacity and named materialization records are setup
         * BOM evidence, however, and must survive so auto-capacity, shadow
         * width, and movement concurrency remain auditable beside throughput.
         */
        // Passive host-only copies are result-owned; do not preserve these
        // submission counts in the measured kernel/router work window.
        result.setup_warmup_arithmetic = benchmarkSetupArithmeticObservation();
        PerfStatsCollector::resetPreserving(
            {"memory",
             "weight_loading",
             "gpu_graph_inventory",
             "moe_overlay_capacity",
             "tp_allreduce_bom",
             "tp_rooted_collective_bom"},
            {
                // Immutable per-layer physical bank selections are setup evidence;
                // preserve this exact family, never unrelated placement/movement.
                {"moe_placement", "routed_expert_weight_selection"},
                // Original admitted capacity survives; cache activity is measured-only.
                {"immutable_lookup_setup", "admitted_owner"},
                {"forward_graph", "full_graph_plan_graphs"},
                {"forward_graph", "graph_replay_plan_graphs"},
                {"forward_graph", "full_graph_capture_executable_nodes"},
                {"forward_graph", "prefill_graph_lifecycle"},
                {"forward_graph", "prefill_graph_phase"},
                {"forward_graph", "prefill_graph_preparation_submission"},
                {"forward_graph", "prefill_graph_preparation_total"},
                {"forward_graph", "prefill_graph_preparation_submissions"},
                {"forward_graph", "prefill_graph_preparation_ready_reuse"},
                {"forward_graph", "decode_graph_phase"},
                {"moe_overlay_activation_epoch",
                 "shared_physical_dispatch_d2h_bytes"},
                {"moe_overlay_transport", "selection"},
                {"moe_overlay_controller",
                 "captured_participant_graphs"},
                {"moe_overlay_residency",
                 "physical_fabrics_materialized"},
                {"moe_overlay_residency",
                 "production_maintenance_composed"},
                {"kernel", "rocm_moe_grouped_prefill_batch_invariant_calls"},
                {"kernel", "cuda_moe_grouped_prefill_active_expert_grid_calls"},
                {"kernel", "cuda_moe_grouped_prefill_swiglu_path_calls"},
                /*
                 * Fused projection schedules are selected while the retained
                 * graph family is captured.  Replays contain only CUDA graph
                 * nodes, so there is no host callback that can republish this
                 * evidence after warmup.  Keep these exact families without
                 * retaining unrelated warmup kernel counters.
                 */
                {"kernel", "cuda_fused_projection_stream_pool_calls"},
                {"kernel", "cuda_native_quantised_small_m_fused_projection_calls"},
            });
        // Also reset executor overhead stats so warmup overhead isn't counted
        runner_->resetExecutorStats();

        // Re-enable GPU stage timeline for actual benchmark runs.
        // Timeline is suppressed only during warmup (which includes one-time costs).
        runner_->setSuppressTimeline(false);

        // Accumulate prefill timelines instead of printing per-iteration.
        // flushStageTimeline() after the loop will print averaged tables.
        runner_->setAccumulatePrefill(true);

        // ========================================================================
        // Benchmark Iterations - Run multiple times and average
        // ========================================================================
        std::vector<double> prefill_times;
        std::vector<double> decode_times;
        std::vector<int> decode_token_counts;
        std::vector<double> decode_token_latencies_ms;
        std::vector<double> decode_inter_token_latencies_ms;
        std::vector<double> decode_tpot_samples_ms;
        std::vector<double> decode_tpot_by_request_sum_ms;
        std::vector<int> decode_tpot_by_request_counts;
        std::string last_generated_text;

        logGPUMemorySnapshot("pre-iter-loop");

        for (int iter = 0; iter < benchmark_iterations; ++iter)
        {
            // Observe completed host records before reset; the reset may itself
            // publish a previous source-service close. Preserve that native
            // window rather than relabeling it as this request's cache work.
            BenchmarkLookupTerminalBracket lookup_terminal;
            lookup_terminal.collection_enabled = PerfStatsCollector::isDomainEnabled("immutable_lookup") ||
                PerfStatsCollector::isDomainEnabled("ngram_lookup");
            if (lookup_terminal.collection_enabled)
                lookup_terminal.before_request = benchmarkLookupTerminalRecords();
            // Reset live request state and force an actual full-prefill sample.
            if (!resetForFullPrefill("measured iteration"))
                return capture_and_return();
            logGPUMemorySnapshot(("after-clear-cache iter=" + std::to_string(iter + 1)).c_str());

            LOG_DEBUG("  Iteration " << (iter + 1) << "/" << benchmark_iterations << "...");
            BenchmarkIterationResult iteration_result;
            iteration_result.iteration = iter + 1;
            iteration_result.lookup_terminal = std::move(lookup_terminal);
            iteration_result.prefill_tokens = result.prefill_tokens;
            iteration_result.moe_runtime_movement_epoch_start =
                runner_ ? runner_->moeRuntimeMovementEpoch() : 0u;
            const auto dynamic_movement_start =
                completedDynamicMovementSnapshot(runner_.get());

            // Run prefill
            KernelProfiler::setCurrentPhase(KernelProfiler::Phase::PREFILL);
            CUDAKernelProfiler::setCurrentPhase(CUDAKernelProfiler::Phase::PREFILL);
            ROCmKernelProfiler::setCurrentPhase(ROCmKernelProfiler::Phase::PREFILL);
            KVCacheProfiler::setCurrentPhase(KVCacheProfiler::Phase::PREFILL);
            GraphExecutorStats::setCurrentPhase(ExecutionPhase::PREFILL);
            auto [prefill_success, prefill_time] = runPrefill(tokens);
            if (!prefill_success)
            {
                LOG_ERROR("Prefill failed on iteration " << (iter + 1));
                if (last_failure_reason_.empty())
                    last_failure_reason_ = "prefill failed on benchmark iteration";
                logGPUMemorySnapshot(("prefill-fail iter=" + std::to_string(iter + 1)).c_str());
                return capture_and_return();
            }
            if (debugEnv().execution.prefill_graph_required)
            {
                PrefixRuntimeStateSnapshot measured_prefill_graph_after =
                    runner_->prefixStateProbe();
                std::string replay_failure;
                if (!prefillGraphProbeShowsReplayAdvance(
                        measured_prefill_graph_baseline,
                        measured_prefill_graph_after,
                        &replay_failure))
                {
                    last_failure_reason_ =
                        "required warmed prefill graph replay was not observed on measured iteration " +
                        std::to_string(iter + 1) + ": " + replay_failure +
                        " (before: " +
                        summarizePrefillGraphProbe(
                            measured_prefill_graph_baseline) +
                        "; after: " +
                        summarizePrefillGraphProbe(
                            measured_prefill_graph_after) + ")";
                    LOG_ERROR(last_failure_reason_);
                    logGPUMemorySnapshot(("prefill-graph-replay-required-fail iter=" + std::to_string(iter + 1)).c_str());
                    return capture_and_return();
                }
                measured_prefill_graph_baseline =
                    std::move(measured_prefill_graph_after);
            }
            prefill_times.push_back(prefill_time);
            iteration_result.prefill_time_ms = prefill_time;
            iteration_result.prefill_tokens_per_sec =
                prefill_time > 0.0
                    ? (static_cast<double>(result.prefill_tokens) * 1000.0) /
                          prefill_time
                    : 0.0;
            logGPUMemorySnapshot(("after-prefill iter=" + std::to_string(iter + 1)).c_str());

            // Run decode (if requested)
            if (n_decode > 0)
            {
                KernelProfiler::setCurrentPhase(KernelProfiler::Phase::DECODE);
                CUDAKernelProfiler::setCurrentPhase(CUDAKernelProfiler::Phase::DECODE);
                ROCmKernelProfiler::setCurrentPhase(ROCmKernelProfiler::Phase::DECODE);
                KVCacheProfiler::setCurrentPhase(KVCacheProfiler::Phase::DECODE);
                GraphExecutorStats::setCurrentPhase(ExecutionPhase::DECODE);
                int eos_token = tokenizer_->eos_token();
                auto decode_result =
                    runDecode(n_decode, eos_token, /*ignore_stop_tokens=*/true);
                if (!decode_result.success)
                {
                    LOG_ERROR("Decode failed on iteration " << (iter + 1));
                    if (!last_failure_reason_.empty())
                    {
                        LOG_ERROR("Decode failure reason: "
                                  << last_failure_reason_);
                    }
                    if (last_failure_reason_.empty())
                        last_failure_reason_ = "decode failed on benchmark iteration";
                    return capture_and_return();
                }
                decode_times.push_back(decode_result.time_ms);
                decode_token_counts.push_back(decode_result.tokens_generated);
                iteration_result.decode_tokens =
                    decode_result.tokens_generated;
                iteration_result.decode_time_ms = decode_result.time_ms;
                iteration_result.decode_tokens_per_sec =
                    decode_result.time_ms > 0.0
                        ? (static_cast<double>(decode_result.tokens_generated) *
                           1000.0) /
                              decode_result.time_ms
                        : 0.0;
                /*
                 * Prefill has already produced the logits for the first
                 * output of every logical request. Keep user-visible emitted
                 * throughput, but also expose the work-normalized rate used
                 * to compare steady decode kernels and protocols. The rule is
                 * a property of autoregressive inference, not ExpertOverlay.
                 */
                iteration_result.decode_after_prefill_tokens = std::max(
                    0,
                    decode_result.tokens_generated - decode_request_batch_);
                iteration_result.decode_after_prefill_tokens_per_sec =
                    decode_result.time_ms > 0.0
                        ? (static_cast<double>(
                               iteration_result.decode_after_prefill_tokens) *
                           1000.0) /
                              decode_result.time_ms
                        : 0.0;
                appendDecodeWindows(
                    &iteration_result,
                    decode_result.token_latencies_ms,
                    config.moe_rebalance.window_size);
                iteration_result.inter_token_latency_ms =
                    summarizeLatencyMs(decode_result.inter_token_latencies_ms);
                iteration_result.tpot_ms =
                    summarizeLatencyMs(decode_result.tpot_samples_ms);
                iteration_result.tpot_by_request_ms = decode_result.tpot_by_request_ms;
                decode_token_latencies_ms.insert(
                    decode_token_latencies_ms.end(),
                    decode_result.token_latencies_ms.begin(),
                    decode_result.token_latencies_ms.end());
                decode_inter_token_latencies_ms.insert(
                    decode_inter_token_latencies_ms.end(),
                    decode_result.inter_token_latencies_ms.begin(),
                    decode_result.inter_token_latencies_ms.end());
                decode_tpot_samples_ms.insert(
                    decode_tpot_samples_ms.end(),
                    decode_result.tpot_samples_ms.begin(),
                    decode_result.tpot_samples_ms.end());
                if (decode_tpot_by_request_sum_ms.size() <
                    decode_result.tpot_by_request_ms.size())
                {
                    decode_tpot_by_request_sum_ms.resize(
                        decode_result.tpot_by_request_ms.size(), 0.0);
                    decode_tpot_by_request_counts.resize(
                        decode_result.tpot_by_request_ms.size(), 0);
                }
                for (size_t slot = 0; slot < decode_result.tpot_by_request_ms.size(); ++slot)
                {
                    if (slot < decode_result.generated_token_ids_by_request.size() &&
                        !decode_result.generated_token_ids_by_request[slot].empty())
                    {
                        decode_tpot_by_request_sum_ms[slot] +=
                            decode_result.tpot_by_request_ms[slot];
                        decode_tpot_by_request_counts[slot] += 1;
                    }
                }
                last_generated_text = decode_result.generated_text;
                iteration_result.generated_token_ids =
                    decode_result.generated_token_ids;
                iteration_result.generated_token_ids_by_request =
                    decode_result.generated_token_ids_by_request;
                result.generated_token_ids = std::move(decode_result.generated_token_ids);
                result.generated_token_ids_by_request =
                    std::move(decode_result.generated_token_ids_by_request);
                const PrefixRuntimeStateSnapshot iteration_state =
                    runner_ ? runner_->prefixStateProbe() : PrefixRuntimeStateSnapshot{};
                /* Request reset also resets the runner-owned MTP ledger. Copy
                 * this request's exact terminal projection before the next
                 * reset so adaptive placement timing can be normalized by
                 * verifier work without enabling hot-path instrumentation. */
                iteration_result.mtp_draft_steps =
                    iteration_state.mtp_draft_steps;
                iteration_result.mtp_accepted_tokens =
                    iteration_state.mtp_accepted_tokens;
                iteration_result.mtp_rejected_tokens =
                    iteration_state.mtp_rejected_tokens;
                iteration_result.mtp_verifier_runs =
                    iteration_state.mtp_verifier_runs;
                iteration_result.mtp_verifier_token_count =
                    iteration_state.mtp_verifier_token_count;
                iteration_result.moe_runtime_movement_epoch =
                    runner_ ? runner_->moeRuntimeMovementEpoch() : 0u;
                if (!has_measured_mtp_state)
                {
                    measured_mtp_state = iteration_state;
                    has_measured_mtp_state = true;
                }
                else
                {
                    accumulateMeasuredMTPState(&measured_mtp_state, iteration_state);
                }
                logGPUMemorySnapshot(("after-decode iter=" + std::to_string(iter + 1)).c_str());
            }
            captureCompletedDynamicMovement(
                &iteration_result, dynamic_movement_start, runner_.get());
            if (iteration_result.lookup_terminal.collection_enabled)
                iteration_result.lookup_terminal.after_request = benchmarkLookupTerminalRecords();
            result.iterations.push_back(std::move(iteration_result));
            LOG_DEBUG("    Prefill: " << std::fixed << std::setprecision(2) << prefill_time << " ms"
                                      << (n_decode > 0 ? ", Decode: " + std::to_string(static_cast<int>(decode_times.back())) + " ms" : ""));
        }

        // ========================================================================
        // Calculate Averages
        // ========================================================================

        // Prefill averages
        double avg_prefill_time = std::accumulate(prefill_times.begin(), prefill_times.end(), 0.0) / prefill_times.size();
        result.prefill_time_ms = avg_prefill_time;
        result.prefill_tokens_per_sec = (result.prefill_tokens * 1000.0) / avg_prefill_time;
        result.prefill_success = true;

        // Decode averages (if applicable)
        if (n_decode > 0 && !decode_times.empty())
        {
            double avg_decode_time = std::accumulate(decode_times.begin(), decode_times.end(), 0.0) / decode_times.size();
            int avg_decode_tokens = std::accumulate(decode_token_counts.begin(), decode_token_counts.end(), 0) / decode_token_counts.size();

            result.decode_time_ms = avg_decode_time;
            result.decode_tokens = avg_decode_tokens;
            result.decode_tokens_per_sec = (avg_decode_tokens * 1000.0) / avg_decode_time;
            result.decode_after_prefill_tokens = std::max(
                0, avg_decode_tokens - decode_request_batch_);
            result.decode_after_prefill_tokens_per_sec =
                (static_cast<double>(result.decode_after_prefill_tokens) *
                 1000.0) /
                avg_decode_time;
            result.decode_latency_mean_ms = meanLatencyMs(decode_token_latencies_ms);
            result.decode_latency_p50_ms = percentileLatencyMs(decode_token_latencies_ms, 0.50);
            result.decode_latency_p90_ms = percentileLatencyMs(decode_token_latencies_ms, 0.90);
            result.decode_token_latencies_ms = std::move(decode_token_latencies_ms);
            result.decode_inter_token_latency_ms =
                summarizeLatencyMs(decode_inter_token_latencies_ms);
            result.decode_inter_token_latencies_ms =
                std::move(decode_inter_token_latencies_ms);
            result.decode_tpot_ms = summarizeLatencyMs(decode_tpot_samples_ms);
            result.decode_tpot_samples_ms = std::move(decode_tpot_samples_ms);
            result.decode_tpot_by_request_ms.resize(decode_tpot_by_request_sum_ms.size(), 0.0);
            for (size_t slot = 0; slot < decode_tpot_by_request_sum_ms.size(); ++slot)
            {
                if (decode_tpot_by_request_counts[slot] > 0)
                {
                    result.decode_tpot_by_request_ms[slot] =
                        decode_tpot_by_request_sum_ms[slot] /
                        static_cast<double>(decode_tpot_by_request_counts[slot]);
                }
            }
            result.decode_success = true;
            result.generated_text = last_generated_text;
        }
        else
        {
            result.decode_success = true;
            result.decode_tokens = 0;
            result.decode_time_ms = 0.0;
            result.decode_tokens_per_sec = 0.0;
            result.decode_after_prefill_tokens = 0;
            result.decode_after_prefill_tokens_per_sec = 0.0;
            result.decode_token_latencies_ms.clear();
            result.decode_latency_mean_ms = 0.0;
            result.decode_latency_p50_ms = 0.0;
            result.decode_latency_p90_ms = 0.0;
            result.decode_inter_token_latencies_ms.clear();
            result.decode_inter_token_latency_ms = {};
            result.decode_tpot_samples_ms.clear();
            result.decode_tpot_ms = {};
            result.decode_tpot_by_request_ms.clear();
            result.generated_token_ids_by_request.clear();
        }

        // Calculate totals
        result.total_time_ms = result.prefill_time_ms + result.decode_time_ms;
        result.success = result.prefill_success && result.decode_success;
        result.failure_reason.clear();

        LOG_INFO("Benchmark complete.");

        if (runner_)
            runner_->drainCompletedDecodeBoundaryMaintenanceDiagnostics();

        return capture_and_return();
    }

    void BenchmarkRunner::printResults(const BenchmarkResult &result)
    {
        const int measurement_iterations = std::max(1, result.measurement_iterations);

        std::print("\n");

        // Title table
        {
            fort::utf8_table title;
            title.set_border_style(FT_DOUBLE2_STYLE);
            std::ostringstream title_ss;
            title_ss << "BENCHMARK RESULTS (average of " << measurement_iterations << " runs after warmup)";
            title << title_ss.str() << fort::endr;
            title[0][0].set_cell_text_align(fort::text_align::center);
            title.row(0).set_cell_row_type(fort::row_type::header);
            std::print("{}", title.to_string());
        }

        // Results table
        fort::utf8_table table;
        table.set_border_style(FT_DOUBLE2_STYLE);

        table << fort::header << "Phase" << "Metric" << "Value" << fort::endr;
        table.column(0).set_cell_text_align(fort::text_align::left);
        table.column(1).set_cell_text_align(fort::text_align::left);
        table.column(2).set_cell_text_align(fort::text_align::right);

        // Input identity is deliberately shown without echoing prompt text.
        table << "INPUT" << "Prompt source"
              << benchmarkPromptSourceToString(result.prompt_source) << fort::endr;
        table << "" << "Prompt bytes" << std::to_string(result.prompt_bytes) << fort::endr;
        if (!result.prompt_file_path.empty())
            table << "" << "Prompt file" << result.prompt_file_path << fort::endr;
        if (!result.prompt_sha256.empty())
            table << "" << "Prompt SHA-256" << result.prompt_sha256 << fort::endr;

        // Prefill results
        if (result.prefill_tokens > 0)
        {
            std::ostringstream tokens_ss, time_ss, throughput_ss;
            tokens_ss << result.prefill_tokens << " tokens";
            time_ss << std::fixed << std::setprecision(2) << result.prefill_time_ms << " ms";
            throughput_ss << std::fixed << std::setprecision(2) << result.prefill_tokens_per_sec << " tok/s";

            table << "PREFILL" << "Tokens" << tokens_ss.str() << fort::endr;
            table << "" << "Time" << time_ss.str() << fort::endr;
            table << "" << "Throughput" << throughput_ss.str() << fort::endr;
        }
        else
        {
            table << "PREFILL" << "(SKIPPED)" << "" << fort::endr;
        }

        table << fort::separator;

        // Decode results
        if (result.decode_tokens > 0)
        {
            std::ostringstream tokens_ss, time_ss, throughput_ss,
                after_prefill_ss;
            tokens_ss << result.decode_tokens << " tokens";
            time_ss << std::fixed << std::setprecision(2) << result.decode_time_ms << " ms";
            throughput_ss << std::fixed << std::setprecision(2) << result.decode_tokens_per_sec << " tok/s";
            after_prefill_ss << std::fixed << std::setprecision(2)
                             << result.decode_after_prefill_tokens_per_sec
                             << " tok/s ("
                             << result.decode_after_prefill_tokens
                             << " tokens)";

            table << "DECODE" << "Tokens" << tokens_ss.str() << fort::endr;
            table << "" << "Time" << time_ss.str() << fort::endr;
            table << "" << "Throughput" << throughput_ss.str() << fort::endr;
            table << "" << "After prefill" << after_prefill_ss.str()
                  << fort::endr;
            if (result.decode_inter_token_latency_ms.samples > 0)
            {
                std::ostringstream itl_ss;
                itl_ss << std::fixed << std::setprecision(2)
                       << result.decode_inter_token_latency_ms.mean_ms << " ms mean, "
                       << result.decode_inter_token_latency_ms.p90_ms << " ms p90, "
                       << result.decode_inter_token_latency_ms.max_ms << " ms max";
                table << "" << "ITL (visible)" << itl_ss.str() << fort::endr;
            }
            if (result.decode_tpot_ms.samples > 0)
            {
                std::ostringstream tpot_ss;
                tpot_ss << std::fixed << std::setprecision(2)
                        << result.decode_tpot_ms.mean_ms << " ms mean, "
                        << result.decode_tpot_ms.p90_ms << " ms p90";
                table << "" << "TPOT (per-req)" << tpot_ss.str() << fort::endr;
            }
        }
        else
        {
            table << "DECODE" << "(SKIPPED)" << "" << fort::endr;
        }

        table << fort::separator;

        // Total
        {
            std::ostringstream time_ss;
            time_ss << std::fixed << std::setprecision(2) << result.total_time_ms << " ms";
            table << "TOTAL" << "Time" << time_ss.str() << fort::endr;

            if (result.prefill_tokens + result.decode_tokens > 0 && result.total_time_ms > 0)
            {
                double total_tokens = result.prefill_tokens + result.decode_tokens;
                double overall_throughput = (total_tokens * 1000.0) / result.total_time_ms;
                std::ostringstream throughput_ss;
                throughput_ss << std::fixed << std::setprecision(2) << overall_throughput << " tok/s (avg)";
                table << "" << "Overall" << throughput_ss.str() << fort::endr;
            }
        }

        std::print("{}", table.to_string());

        const auto &prefix_state = result.prefix_state;
        if (hasPrefixOrMTPStats(prefix_state))
        {
            fort::utf8_table state_table;
            state_table.set_border_style(FT_DOUBLE2_STYLE);
            state_table << fort::header << "PREFIX / MTP STATE" << "Value" << fort::endr;
            state_table.column(0).set_cell_text_align(fort::text_align::left);
            state_table.column(1).set_cell_text_align(fort::text_align::right);

            {
                std::ostringstream status;
                status << (prefix_state.prefix_cache_config_enabled ? "enabled" : "disabled")
                       << ", " << (prefix_state.prefix_cache_ready ? "ready" : "not ready");
                if (prefix_state.prefix_cache_bypassed)
                {
                    status << ", bypassed";
                    if (!prefix_state.prefix_cache_bypass_reason.empty())
                    {
                        status << " (" << prefix_state.prefix_cache_bypass_reason << ")";
                    }
                }
                state_table << "Prefix cache" << status.str() << fort::endr;
            }
            if (prefix_state.prefix_request.enabled ||
                prefix_state.prefix_request.requested_tokens != 0 ||
                prefix_state.prefix_request.matched_tokens != 0 ||
                prefix_state.prefix_request.bypassed)
            {
                const auto &request = prefix_state.prefix_request;
                std::ostringstream summary;
                if (request.bypassed)
                {
                    summary << "bypassed";
                    if (!request.bypass_reason.empty())
                        summary << " (" << request.bypass_reason << ")";
                }
                else if (request.hit)
                {
                    summary << "hit";
                }
                else if (request.partial_hit)
                {
                    summary << "partial-hit";
                }
                else
                {
                    summary << "miss";
                }
                summary << ", requested " << request.requested_tokens
                        << ", matched " << request.matched_tokens
                        << " tokens/" << request.matched_blocks
                        << " blocks, tier " << request.storage_tier;
                if (request.terminal_logits_restored || request.terminal_hidden_restored)
                {
                    summary << ", terminal logits "
                            << (request.terminal_logits_restored ? "restored" : "not restored")
                            << ", hidden "
                            << (request.terminal_hidden_restored ? "restored" : "not restored");
                }
                state_table << "Prefix request" << summary.str() << fort::endr;
            }
            if (prefix_state.prefix_cache_bypasses != 0 ||
                prefix_state.prefix_cache_unsupported_backend_bypasses != 0 ||
                prefix_state.prefix_cache_fingerprint_bypasses != 0 ||
                prefix_state.prefix_cache_terminal_state_bypasses != 0)
            {
                std::ostringstream bypasses;
                bypasses << prefix_state.prefix_cache_bypasses << " total, "
                         << prefix_state.prefix_cache_unsupported_backend_bypasses << " unsupported, "
                         << prefix_state.prefix_cache_fingerprint_bypasses << " fingerprint, "
                         << prefix_state.prefix_cache_terminal_state_bypasses << " terminal-state";
                state_table << "Bypasses" << bypasses.str() << fort::endr;
            }
            {
                std::ostringstream lookups;
                lookups << prefix_state.prefix_cache_lookups << " lookups, "
                        << prefix_state.prefix_cache_hits << " hits, "
                        << prefix_state.prefix_cache_partial_hits << " partial, "
                        << prefix_state.prefix_cache_misses << " misses";
                state_table << "Lookup results" << lookups.str() << fort::endr;
            }
            {
                std::ostringstream matched;
                matched << prefix_state.prefix_cache_matched_blocks << " blocks, "
                        << prefix_state.prefix_cache_matched_tokens << " tokens";
                state_table << "Matched prefix" << matched.str() << fort::endr;
            }
            {
                std::ostringstream storage;
                storage << prefix_state.prefix_cache_stores << " stores, "
                        << prefix_state.prefix_cache_evictions << " evictions, "
                        << prefix_state.prefix_cache_promotions << " promotions, "
                        << prefix_state.prefix_cache_disk_hydrations << " hydrations";
                state_table << "Storage events" << storage.str() << fort::endr;
            }
            {
                std::ostringstream bytes;
                bytes << "RAM " << formatByteCount(prefix_state.prefix_cache_ram_bytes)
                      << ", device " << formatByteCount(prefix_state.prefix_cache_device_bytes)
                      << ", disk " << formatByteCount(prefix_state.prefix_cache_disk_bytes);
                state_table << "Resident bytes" << bytes.str() << fort::endr;
            }
            {
                std::ostringstream payload;
                payload << "hybrid " << formatByteCount(prefix_state.prefix_cache_hybrid_state_bytes)
                        << ", MTP " << formatByteCount(prefix_state.prefix_cache_mtp_state_bytes)
                        << ", terminal hits " << prefix_state.prefix_cache_terminal_state_hits;
                state_table << "Payload state" << payload.str() << fort::endr;
            }
            if (prefix_state.prefill_chunk_schedules != 0 ||
                prefix_state.prefill_chunk_successful_schedules != 0 ||
                prefix_state.prefill_chunks != 0 ||
                prefix_state.prefill_chunk_real_tokens != 0 ||
                prefix_state.prefill_chunk_padded_tokens != 0 ||
                prefix_state.prefill_chunk_failures != 0)
            {
                std::ostringstream chunked;
                chunked << prefix_state.prefill_chunk_successful_schedules
                        << "/" << prefix_state.prefill_chunk_schedules
                        << " schedules, "
                        << prefix_state.prefill_chunks << " chunks, "
                        << prefix_state.prefill_chunk_real_tokens << " real tokens, "
                        << prefix_state.prefill_chunk_padded_tokens << " padded tokens, "
                        << prefix_state.prefill_chunk_failures << " failures";
                state_table << "Prefill chunks" << chunked.str() << fort::endr;
            }

            if (prefix_state.mtp_draft_steps != 0 ||
                prefix_state.mtp_accepted_tokens != 0 ||
                prefix_state.mtp_rejected_tokens != 0 ||
                prefix_state.mtp_rollbacks != 0 ||
                prefix_state.mtp_bypasses != 0 ||
                prefix_state.mtp_verifier_runs != 0 ||
                prefix_state.mtp_verifier_token_count != 0 ||
                prefix_state.mtp_transaction_commits != 0 ||
                prefix_state.mtp_transaction_rollbacks != 0 ||
                prefix_state.mtp_transaction_validation_failures != 0 ||
                prefix_state.mtp_unsafe_verifier_state_rejections != 0 ||
                prefix_state.mtp_config_enabled ||
                prefix_state.mtp_bypassed)
            {
                state_table << fort::separator;
                {
                    std::ostringstream status;
                    status << (prefix_state.mtp_config_enabled ? "enabled" : "disabled");
                    if (prefix_state.mtp_bypassed)
                    {
                        status << ", bypassed";
                        if (!prefix_state.mtp_bypass_reason.empty())
                        {
                            status << " (" << prefix_state.mtp_bypass_reason << ")";
                        }
                    }
                    state_table << "MTP" << status.str() << fort::endr;
                }
                if (prefix_state.mtp_request.enabled ||
                    prefix_state.mtp_request.bypassed ||
                    prefix_state.mtp_request.adaptive_depth_enabled ||
                    prefix_state.mtp_request.draft_steps != 0 ||
                    prefix_state.mtp_request.accepted_tokens != 0 ||
                    prefix_state.mtp_request.rejected_tokens != 0 ||
                    prefix_state.mtp_request.rollbacks != 0)
                {
                    const auto &request = prefix_state.mtp_request;
                    std::ostringstream mtp_request;
                    mtp_request << request.draft_steps << " draft steps, "
                                << request.accepted_tokens << " accepted, "
                                << request.rejected_tokens << " rejected, "
                                << request.rollbacks << " rollbacks, "
                                << std::fixed << std::setprecision(2)
                                << (request.acceptance_rate * 100.0) << "% acceptance";
                    if (request.adaptive_depth_enabled)
                    {
                        mtp_request << ", depth_policy=" << request.depth_policy_mode
                                    << " depth=" << request.current_depth
                                    << " [" << request.min_depth << "," << request.max_depth << "]"
                                    << " updates=" << request.depth_policy_updates;
                        if (!request.last_depth_policy_reason.empty())
                            mtp_request << " last=" << request.last_depth_policy_reason;
                    }
                    if (request.bypassed)
                    {
                        mtp_request << ", bypassed";
                        if (!request.bypass_reason.empty())
                            mtp_request << " (" << request.bypass_reason << ")";
                    }
                    state_table << "MTP request" << mtp_request.str() << fort::endr;
                }
                {
                    std::ostringstream mtp;
                    mtp << prefix_state.mtp_draft_steps << " draft steps, "
                        << prefix_state.mtp_accepted_tokens << " accepted, "
                        << prefix_state.mtp_rejected_tokens << " rejected, "
                        << prefix_state.mtp_rollbacks << " rollbacks, "
                        << prefix_state.mtp_bypasses << " bypasses, "
                        << prefix_state.mtp_verifier_runs << " verifier runs, "
                        << prefix_state.mtp_verifier_token_count << " verifier tokens, "
                        << prefix_state.mtp_transaction_commits << " tx commits, "
                        << prefix_state.mtp_transaction_rollbacks << " tx rollbacks, "
                        << prefix_state.mtp_transaction_validation_failures << " tx validation failures, "
                        << "depth=" << prefix_state.mtp_current_depth
                        << " [" << prefix_state.mtp_min_depth << "," << prefix_state.mtp_max_depth << "]"
                        << " depth_updates=" << prefix_state.mtp_depth_policy_updates
                        << " promotions=" << prefix_state.mtp_depth_policy_promotions
                        << " demotions=" << prefix_state.mtp_depth_policy_demotions;
                    state_table << "MTP decode" << mtp.str() << fort::endr;
                }
            }

            std::print("{}", state_table.to_string());
        }

        // Flush accumulated GPU stage timeline (prefill + decode + TP orchestrator)
        // This prints after BENCHMARK RESULTS for cleaner output ordering.
        if (runner_)
        {
            runner_->flushStageTimeline();
        }

        const bool print_legacy_profile_tables = debugEnv().profile.enabled;

        // Print kernel profiling summary only for the legacy human-readable profiling mode.
        if (print_legacy_profile_tables)
        {
            // Kernel profilers accumulate stats across ALL benchmark iterations,
            // but result.prefill_time_ms/decode_time_ms are averages.
            // Scale wall clocks and token counts by iteration count so %
            // calculations use the total accumulated wall clock as denominator.
            uint64_t total_tokens = (result.prefill_tokens + result.decode_tokens) * measurement_iterations;
            double total_prefill_ms = result.prefill_time_ms * measurement_iterations;
            double total_decode_ms = result.decode_time_ms * measurement_iterations;
            uint64_t total_prefill_tokens = result.prefill_tokens * measurement_iterations;
            uint64_t total_decode_tokens = result.decode_tokens * measurement_iterations;

            KernelProfiler::printSummary(total_tokens, total_prefill_ms, total_decode_ms,
                                         total_prefill_tokens, total_decode_tokens);

            KVCacheProfiler::printSummary();

            // Skip per-kernel profiling when GPU stage timing is active —
            // the GPU Stage Timeline provides strictly superior coverage
            // (all stages, GPU-event precision) vs hand-instrumented subset.
            if (!debugEnv().gpu_stage_timing)
            {
                CUDAKernelProfiler::printSummary(total_tokens, total_prefill_ms, total_decode_ms,
                                                 total_prefill_tokens, total_decode_tokens);
                ROCmKernelProfiler::printSummary(total_tokens, total_prefill_ms, total_decode_ms,
                                                 total_prefill_tokens, total_decode_tokens);
            }
        }

        // Export host-side executor timing into the unified perf collector even
        // when the legacy human table is suppressed.
        if (runner_)
        {
            const auto *stats = runner_->executorStats();
            if (stats && stats->total_stages_executed > 0)
            {
                stats->recordPerfStats();
            }
        }

        // Print the legacy executor table only for LLAMINAR_PROFILE_KERNELS=1.
        // These are host executor timings, not GPU stage timings; graph-captured
        // execution is represented in forward_graph/stage_gpu perf records.
        if (print_legacy_profile_tables && runner_)
        {
            const auto *stats = runner_->executorStats();
            if (stats && stats->total_stages_executed > 0)
            {
                uint64_t ep_prefill = result.prefill_tokens * measurement_iterations;
                uint64_t ep_decode = result.decode_tokens * measurement_iterations;
                stats->printProfilingSummary(ep_prefill, ep_decode);
            }
        }

        // Print weight loading profiling if enabled
        if (print_legacy_profile_tables)
        {
            std::string wl_summary = WeightLoadingProfiler::getSummary();
            if (!wl_summary.empty())
            {
                std::print("{}", wl_summary);
            }
        }

        // Print decode loop inter-step overhead (sampling + broadcast + housekeeping)
        if (print_legacy_profile_tables && !decode_loop_profile_.empty())
        {
            const auto &dlp = decode_loop_profile_;
            double avg_sampler_us = dlp.sampler_total_us / dlp.decode_tokens;
            double avg_inter_step_us = dlp.inter_step_total_us / dlp.decode_tokens;
            double avg_other_us = avg_inter_step_us - avg_sampler_us;
            if (avg_other_us < 0)
                avg_other_us = 0;
            double decode_wall_ms = result.decode_time_ms;
            double inter_step_pct = (dlp.inter_step_total_us / 1000.0 / measurement_iterations) / decode_wall_ms * 100.0;

            fort::utf8_table tbl;
            tbl.set_border_style(FT_DOUBLE2_STYLE);
            tbl << fort::header << "DECODE LOOP OVERHEAD" << "AVG/token" << "% of decode" << fort::endr;
            {
                std::ostringstream s;
                s << std::fixed << std::setprecision(1) << avg_sampler_us << " μs";
                std::ostringstream p;
                p << std::fixed << std::setprecision(1)
                  << (dlp.sampler_total_us / 1000.0 / measurement_iterations) / decode_wall_ms * 100.0 << "%";
                tbl << "  Sampling (argmax)" << s.str() << p.str() << fort::endr;
            }
            {
                std::ostringstream s;
                s << std::fixed << std::setprecision(1) << avg_other_us << " μs";
                std::ostringstream p;
                double other_total_us = dlp.inter_step_total_us - dlp.sampler_total_us;
                if (other_total_us < 0)
                    other_total_us = 0;
                p << std::fixed << std::setprecision(1)
                  << (other_total_us / 1000.0 / measurement_iterations) / decode_wall_ms * 100.0 << "%";
                tbl << "  Other (broadcast, prep)" << s.str() << p.str() << fort::endr;
            }
            tbl << fort::separator;
            {
                std::ostringstream s;
                s << std::fixed << std::setprecision(1) << avg_inter_step_us << " μs";
                std::ostringstream p;
                p << std::fixed << std::setprecision(1) << inter_step_pct << "%";
                tbl << "  TOTAL inter-step" << s.str() << p.str() << fort::endr;
            }
            tbl.column(0).set_cell_text_align(fort::text_align::left);
            tbl.column(1).set_cell_text_align(fort::text_align::right);
            tbl.column(2).set_cell_text_align(fort::text_align::right);
            std::print("{}", tbl.to_string());
        }

        if (!PerfStatsCollector::flushFromEnv())
        {
            std::print("Warning: failed to write one or more perf stats export files.\n");
        }

        // Status
        if (result.success)
        {
            std::print("\n✓ Benchmark completed successfully.\n");
        }
        else
        {
            std::print("\n✗ Benchmark failed.\n");
        }

        std::println("");
    }

} // namespace llaminar2
