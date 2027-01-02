/**
 * @file OrchestrationRunnerRuntime.cpp
 * @brief OrchestrationRunner state accessors, diagnostics/snapshots, sampling helpers, and MPI worker loop.
 */

#include "OrchestrationRunnerInternal.h"
#include "execution/config/GPUServingSelection.h"
#include "execution/config/PackedCPUServingSelection.h"
#include "execution/serving/ModelServingState.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "utils/Sha256.h"
#include "execution/serving/SingleRequestSession.h"
#include "planning/GPUServingDeclaration.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingPooledTier.h"
#include "execution/serving/GPUServingSession.h"
#include "planning/ServingPoolAgreement.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUColdExecutionRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include <bit>
#include <filesystem>
#include <chrono>
#include <numeric>
#include <random>
#include <set>
#include "utils/DebugEnv.h"
#include "utils/Logger.h"

namespace llaminar2
{
    // =========================================================================
    // Configuration
    // =========================================================================

    const RankExecutionPlan &OrchestrationRunner::executionPlan() const
    {
        return plan_;
    }

    const OrchestrationConfig &OrchestrationRunner::config() const
    {
        return config_;
    }

    const MTPRuntimeConfig &OrchestrationRunner::retainedMTPConfig() const noexcept
    {
        /* A disabled initial request may still reserve the complete MTP graph
         * envelope. Prefer that plan-owned physical contract whenever it
         * carries capacity; only pre-plan/test runners fall back to config_. */
        if (retainsMTPGraphCapacity(plan_.runtime.mtp))
            return plan_.runtime.mtp;
        return config_.mtp;
    }

    MTPRuntimeConfig OrchestrationRunner::activeMTPRequestConfig() const
    {
        const MTPRuntimeConfig &retained = retainedMTPConfig();
        auto active = resolveMTPSamplingRequestConfig(
            retained,
            mtp_request_policy_.value_or(
                makeMTPRequestPolicy(retained)),
            active_sampling_params_);
        // Both host and device-controller admission consume this same context.
        // Previously only the host controller received backend/model identity,
        // leaving the GPU ABI on a different, untrained initial-depth policy.
        if (runner_)
        {
            active = resolveMTPRequestDepthPolicyContext(
                std::move(active), runner_->primaryDeviceId(), model_ctx_.get());
            active.depth_policy.scope = mtpDepthPolicyScope();
        }
        return active;
    }

    MTPDepthPolicyScope OrchestrationRunner::mtpDepthPolicyScope() const
    {
        auto scope = mtp_depth_policy_scope_geometry_;
        if (!scope.specified() || !runner_)
            return {};
        const auto request = mtp_request_policy_.value_or(makeMTPRequestPolicy(retainedMTPConfig()));
        const auto topology = request.depth_policy.mode == MTPDepthPolicyMode::Dynamic
            ? DeviceGenerationLoopTopology::DynamicDepth : DeviceGenerationLoopTopology::FixedDepth;
        const auto policy = runner_->deviceGenerationExecutionPolicy(topology);
        if (policy == DeviceGenerationExecutionPolicy::Unsupported && runner_->primaryDeviceId().is_gpu())
            return {};
        const auto role = runner_->primaryDeviceId().is_cpu() ? MTPVerifierExecutionRole::Standalone
            : mtpVerifierExecutionRole(policy);
        scope.verifier_width_policy = resolveMTPVerifierPhysicalWidthPolicy(role, request.depth_policy.mode);
        return scope;
    }

    const char *OrchestrationRunner::mtpDepthPolicyScopeGenericReason() const
    {
        if (mtp_depth_policy_scope_geometry_.specified() && !mtpDepthPolicyScope().specified())
            return "unsupported_generation_policy";
        return mtp_depth_policy_scope_generic_reason_;
    }

    bool OrchestrationRunner::mtpRequestPolicyTransitionIsIdle() const noexcept
    {
        /* Every listed value is request-owned. The retained graph family,
         * prefix archive, prepared weights, and ExpertOverlay placement epoch
         * intentionally do not participate in this admission decision. */
        return initialization_lifecycle_.readyForInference() && runner_ && runner_->get_position() == 0 &&
               !prefill_logits_ready_ && !ready_mtp_condition_ &&
               !pending_mtp_condition_token_ &&
               !pending_mtp_condition_params_ &&
               !pending_mtp_condition_resident_state_ &&
               !prelaunched_mtp_first_sidecar_resident_state_ &&
               !prelaunched_mtp_first_sidecar_params_ &&
               batched_request_states_.empty();
    }

    bool OrchestrationRunner::configureMTPRequestPolicy(
        const MTPRequestPolicy &policy)
    {
        if (!mtpRequestPolicyTransitionIsIdle())
        {
            return setError(
                "MTP request policy may change only on an initialized, reset runner with no live request state");
        }
        if (const auto error =
                validateMTPRequestPolicy(policy, retainedMTPConfig()))
        {
            return setError(*error);
        }
        request_state_clean_ = false;

        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->world_size() > 1 &&
            mpi_ctx_->rank() == mpi_coordinated_root_rank_)
        {
            /* Policy selection is a request-admission command, not mutable
             * model state. Publish the complete value before changing the
             * root so a failed wire transfer cannot leave ranks selecting
             * different retained transactions. */
            broadcastCommand(MPICommand::SET_MTP_REQUEST_POLICY);
            MTPRequestPolicyWire wire = encodeMTPRequestPolicy(policy);
            mpi_ctx_->broadcast_int32(
                wire.data(), wire.size(), mpi_coordinated_root_rank_);
        }

        mtp_request_policy_ = policy;
        /* The depth controller and counters are request-owned derivatives of
         * this policy. Rebuild the controller lazily on the next decode; graph
         * and weight owners remain untouched. */
        mtp_depth_controller_.reset();
        mtp_stats_ = {};
        mtp_bypassed_ = false;
        mtp_bypass_recorded_for_request_ = false;
        mtp_bypass_reason_.clear();
        PerfStatsCollector::addCounter(
            "mtp",
            "request_policy_publications",
            1.0,
            "request_admission",
            runner_->primaryDeviceId().toString(),
            {{"enabled", policy.enabled ? "true" : "false"},
             {"depth_policy",
              mtpDepthPolicyModeToString(policy.depth_policy.mode)},
             {"maximum_execution_depth",
              std::to_string(
                  policy.enabled
                      ? (policy.depth_policy.mode == MTPDepthPolicyMode::Fixed
                             ? policy.draft_tokens
                             : (policy.depth_policy.max_depth > 0
                                    ? policy.depth_policy.max_depth
                                    : defaultMTPAdaptiveMaximumDraftDepth()))
                      : 0)}});
        return true;
    }

    MTPRequestPolicy OrchestrationRunner::mtpRequestPolicy() const
    {
        return mtp_request_policy_.value_or(
            makeMTPRequestPolicy(retainedMTPConfig()));
    }

    // =========================================================================
    // Status
    // =========================================================================

    bool OrchestrationRunner::isInitialized() const
    {
        return initialization_lifecycle_.readyForInference();
    }

    const std::string &OrchestrationRunner::lastError() const
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return last_error_;
    }

    int OrchestrationRunner::vocabSize() const
    {
        if (!runner_)
        {
            return 0;
        }
        return runner_->vocab_size();
    }

    int OrchestrationRunner::currentPosition() const
    {
        if (!runner_)
        {
            return 0;
        }
        return runner_->get_position();
    }

    void OrchestrationRunner::ensureFiniteDevicePlacementArmed()
    {
        if(finite_device_placement_submission_!=FiniteDevicePlacementSubmission::PendingArm)return;
        if(!moe_overlay_device_controller_graph_service_)
            throw std::logic_error("Device finite placement lost its original controller owner");
        // Public clearCache has already retired the previous source producer.
        // Every original owner Arm terminal precedes any new source or follower.
        try {
            moe_overlay_device_controller_graph_service_->runFinitePlacementBoundary(
                DeviceMoEOverlayEpochParentAction::Arm);
        } catch(const std::exception &error) {
            // Some original owners may already be Armed. Without the failed
            // owner's native proof no host flag may certify rollback/reuse.
            LOG_ERROR("Device finite placement Arm lost original native proof: " << error.what());
            std::terminate();
        } catch(...) {
            LOG_ERROR("Device finite placement Arm lost original native proof through a nonstandard exception");
            std::terminate();
        }
        finite_device_placement_submission_=FiniteDevicePlacementSubmission::Armed;
    }

    void OrchestrationRunner::withMoEOverlayDevicePlacementScope(const std::function<void()> &body)
    {
        if(!body || !initialization_lifecycle_.readyForInference() || !runner_ || !model_ctx_ ||
           !physical_memory_authority_ || !moe_overlay_device_controller_graph_service_ ||
           runner_->moeOverlayAuthorityExecution()!=MoEOverlayAuthorityExecutionKind::DeviceResident ||
           !config_.moe_routed_expert_plan ||
           MoEExpertOwnerMap::usesCPUJointFragments(*config_.moe_routed_expert_plan) ||
           config_.moe_rebalance.mode!=MoERebalanceRuntimeMode::Dynamic ||
           (mpi_ctx_ && mpi_ctx_->world_size()!=1) ||
           finite_device_placement_submission_!=FiniteDevicePlacementSubmission::Inactive)
            throw std::logic_error("Finite device placement requires its ready original rank-local device authority");
        finite_device_placement_submission_=FiniteDevicePlacementSubmission::PendingArm;
        std::exception_ptr failure;
        try { body(); } catch(...) { failure=std::current_exception(); }
        if(finite_device_placement_submission_==FiniteDevicePlacementSubmission::Armed) {
            try {
                // The device rejects End if any actual child still owns a bank.
                // Missing native proof is fatal, never a successful scope close.
                moe_overlay_device_controller_graph_service_->runFinitePlacementBoundary(
                    DeviceMoEOverlayEpochParentAction::Close);
            } catch(const std::exception &error) {
                if(failure) {
                    try {std::rethrow_exception(failure);}
                    catch(const std::exception &original) {
                        LOG_ERROR("Original finite device request failed: " << original.what());
                    } catch(...) {
                        LOG_ERROR("Original finite device request failed with a nonstandard exception");
                    }
                }
                LOG_ERROR("Device finite placement cannot retire its original parent: " << error.what());
                std::terminate();
            } catch(...) {
                if(failure) {
                    try {std::rethrow_exception(failure);}
                    catch(const std::exception &original) {
                        LOG_ERROR("Original finite device request failed: " << original.what());
                    } catch(...) {
                        LOG_ERROR("Original finite device request failed with a nonstandard exception");
                    }
                }
                LOG_ERROR("Device finite placement closure lost original native proof through a nonstandard exception");
                std::terminate();
            }
        } else if(!failure) {
            failure=std::make_exception_ptr(std::logic_error(
                "Finite device placement callback executed no original request"));
        }
        finite_device_placement_submission_=FiniteDevicePlacementSubmission::Inactive;
        if(failure)std::rethrow_exception(failure);
    }

    MoEOverlayInferencePlacementScopeObservation
    OrchestrationRunner::withMoEOverlayInferencePlacementScope(const std::function<void()> &body)
    {
        if (!initialization_lifecycle_.readyForInference() || !runner_ || !model_ctx_ ||
            !physical_memory_authority_ || !moe_expert_overlay_residency_authority_ ||
            !moe_overlay_inference_transaction_coordinator_ ||
            !config_.moe_routed_expert_plan ||
            !MoEExpertOwnerMap::usesCPUJointFragments(*config_.moe_routed_expert_plan) ||
            (mpi_ctx_ && mpi_ctx_->rank() != mpi_coordinated_root_rank_))
            throw std::logic_error("Finite placement scope requires its ready original host-coordinated model/source/PMA root");
        // Retain the original coordinator (and its original shared authority)
        // across synchronous public reset/request calls. No replacement runner,
        // source, physical byte authority, or follower admission is created.
        const auto coordinator = moe_overlay_inference_transaction_coordinator_;
        return coordinator->withMoEOverlayInferencePlacementScope(body);
    }

    void OrchestrationRunner::clearCache()
    {
        /*
         * SHUTDOWN is a terminal command-channel transition on every rank.
         * A request reset after that transition cannot be coordinated because
         * followers have deliberately left their receive loops. Reject it
         * before either the root publishes another command or a follower
         * advances process-local state against an absent authority.
         */
        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->world_size() > 1 &&
            mpi_worker_command_lifecycle_ ==
                MPIWorkerCommandLifecycle::ShutdownPublished)
        {
            LLAMINAR_UNREACHABLE(
                "Cannot clear request state after the MPI worker command channel "
                "has closed; construct a new OrchestrationRunner for the next "
                "serving session");
        }

        const bool is_coordinated_worker =
            mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->world_size() > 1 &&
            mpi_ctx_->rank() != mpi_coordinated_root_rank_;
        const bool can_skip_redundant_reset =
            !is_coordinated_worker &&
            request_state_clean_ &&
            mtpRequestPolicyTransitionIsIdle() &&
            (!runner_ || runner_->get_position() == 0);

        if (!can_skip_redundant_reset)
        {
            request_state_clean_ = false;
            // Request-boundary reset: broadcast to worker ranks so they clear
            // KV/recurrent state in lockstep while preserving reusable graph caches.
            if (mpi_coordinated_mode_ && mpi_ctx_ &&
                mpi_ctx_->rank() == mpi_coordinated_root_rank_ &&
                mpi_ctx_->world_size() > 1)
                broadcastCommand(MPICommand::CLEAR_CACHE);

            resetUnderlyingRunnerRequestState("request-clear-cache");
            if (!advanceMoEOverlayCollectiveRequestGeneration("request-clear-cache"))
            {
                throw std::runtime_error(
                    "clearCache() could not publish a fresh graph-native MoE "
                    "overlay collective generation");
            }
            retireMTPRequestContinuationState();
            device_generation_admission_.reset();
            generation_request_seeds_.reset();
            device_generation_terminal_ledger_authoritative_ = false;
            device_generation_embedded_moe_maintenance_pending_ack_ = false;
            hosted_device_generation_decode_progress_retired_.store(
                0u, std::memory_order_release);
            clearBatchedDecodeState();
            request_state_clean_ = !is_coordinated_worker;
        }
        // The DSpark publication boundary is request state: drop it even when
        // the clean-state skip applies. The token budget keeps its caller-owned
        // lifetime (callers set and clear it around each request).
        decode_step_boundary_.reset();
        sampler_ = Sampler(active_sampling_params_.seed);
        mtp_bypassed_ = false;
        mtp_bypass_recorded_for_request_ = false;
        mtp_bypass_reason_.clear();
        /*
         * clearCache() is the request boundary used by benchmark iterations
         * and server sessions. Keep adaptive-depth state request-scoped so the
         * reported counters and current depth describe the same request.
         */
        if (mtp_depth_controller_)
        {
            mtp_depth_controller_->reset();
        }
        mtp_stats_ = {};
    }

    bool OrchestrationRunner::purgePrefixCache()
    {
        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->world_size() > 1 &&
            mpi_worker_command_lifecycle_ ==
                MPIWorkerCommandLifecycle::ShutdownPublished)
        {
            LLAMINAR_UNREACHABLE(
                "Cannot purge reusable prefix state after the MPI worker command "
                "channel has closed");
        }

        request_state_clean_ = false;
        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->rank() == mpi_coordinated_root_rank_ &&
            mpi_ctx_->world_size() > 1)
        {
            broadcastCommand(MPICommand::PURGE_PREFIX_CACHE);
        }

        if (!runner_)
            return true;
        if (!runner_->purgePrefixCache())
        {
            last_error_ =
                "Reusable prefix-cache purge was rejected by an active cache lease";
            return false;
        }
        return true;
    }

    void OrchestrationRunner::drainCompletedDecodeBoundaryMaintenanceDiagnostics()
    {
        if (runner_)
            runner_->drainCompletedDecodeBoundaryMaintenanceDiagnostics();
    }

    RequestRuntimeSummary OrchestrationRunner::requestRuntimeSummary() const
    {
        // Every input is already owned by this request authority or surfaced
        // in its validated terminal result. Never walk child/device state here.
        RequestRuntimeSummary summary;
        const MTPRuntimeConfig mtp = activeMTPRequestConfig();
        summary.mtp_request.current_depth =
            device_generation_terminal_ledger_authoritative_
                ? mtp_stats_.current_depth
                : (mtp_depth_controller_
                       ? mtp_depth_controller_->currentDepth()
                       : std::max(0, mtp.draft_tokens));
        summary.mtp_request.min_depth =
            mtp_depth_controller_ ? mtp_depth_controller_->minDepth()
                                  : std::max(0, mtp.draft_tokens);
        summary.mtp_request.max_depth =
            mtp_depth_controller_ ? mtp_depth_controller_->maxDepth()
                                  : std::max(0, mtp.draft_tokens);
        summary.prefix_request = prefix_request_summary_;
        summary.mtp_request.enabled = mtp.enabled;
        summary.mtp_request.bypassed = mtp_bypassed_;
        summary.mtp_request.bypass_reason = mtp_bypass_reason_;
        summary.mtp_request.verify_mode = mtpVerifyModeToString(mtp.verify_mode);
        summary.mtp_request.stochastic_verify =
            mtp.verify_mode == MTPVerifyMode::SpeculativeSampling;
        summary.mtp_request.adaptive_depth_enabled =
            mtp.depth_policy.mode != MTPDepthPolicyMode::Fixed;
        summary.mtp_request.depth_policy_mode =
            mtpDepthPolicyModeToString(mtp.depth_policy.mode);
        if (const auto &block = plan_.speculation)
        {
            summary.mtp_request.enabled = true;
            summary.mtp_request.min_depth = summary.mtp_request.max_depth = block->comparisons();
            summary.mtp_request.current_depth = mtp_stats_.current_depth;
            summary.mtp_request.stochastic_verify = !active_sampling_params_.is_greedy();
            summary.mtp_request.verify_mode = mtpVerifyModeToString(summary.mtp_request.stochastic_verify
                ? MTPVerifyMode::SpeculativeSampling : MTPVerifyMode::Greedy);
            summary.mtp_request.method = drafterMethodName(block->method());
            summary.mtp_request.source = drafterOriginName(block->origin());
            const bool fixed = block->depthPolicy() == deepseek4::SpeculativeDepthPolicy::Fixed;
            if (!fixed) summary.mtp_request.min_depth = 0;
            summary.mtp_request.adaptive_depth_enabled = !fixed;
            summary.mtp_request.depth_policy_mode =
                mtpDepthPolicyModeToString(fixed ? MTPDepthPolicyMode::Fixed : MTPDepthPolicyMode::Dynamic);
        }
        summary.mtp_request.depth_policy_updates = mtp_stats_.depth_policy_updates;
        if (device_generation_terminal_ledger_authoritative_)
        {
            /*
             * Native generation owns every adaptive transition after admission.
             * The terminal ledger currently exports aggregate transition counts,
             * not a host-readable per-window decision enum.  Reporting the
             * dormant host controller's reason beside the device-selected depth
             * would manufacture a mixed-authority diagnostic.
             */
            summary.mtp_request.last_depth_policy_reason =
                "device_terminal_ledger";
        }
        else if (mtp_depth_controller_)
        {
            summary.mtp_request.last_depth_policy_reason =
                toString(mtp_depth_controller_->lastDecision().reason);
        }
        summary.mtp_request.draft_steps = mtp_stats_.draft_steps;
        summary.mtp_request.accepted_tokens = mtp_stats_.accepted_tokens;
        summary.mtp_request.rejected_tokens = mtp_stats_.rejected_tokens;
        summary.mtp_request.rollbacks = mtp_stats_.rollbacks;
        // Rejections count transactions, not all unaccepted draft suffixes.
        // The attempted-draft ledger is the token denominator at every depth.
        summary.mtp_request.acceptance_rate =
            mtp_stats_.draft_steps > 0
                ? static_cast<double>(mtp_stats_.accepted_tokens) / static_cast<double>(mtp_stats_.draft_steps)
                : 0.0;
        summary.mtp_request.stochastic_accept_tests = mtp_stats_.stochastic_accept_tests;
        summary.mtp_request.stochastic_accepts = mtp_stats_.stochastic_accepts;
        summary.mtp_request.stochastic_residual_samples =
            mtp_stats_.stochastic_residual_samples;
        summary.mtp_request.stochastic_terminal_samples =
            mtp_stats_.stochastic_terminal_samples;
        summary.mtp_request.stochastic_acceptance_rate =
            mtp_stats_.stochastic_accept_tests > 0
                ? static_cast<double>(mtp_stats_.stochastic_accepts) /
                      static_cast<double>(mtp_stats_.stochastic_accept_tests)
                : 0.0;
        summary.mtp_verifier_runs = mtp_stats_.verifier_runs;
        summary.mtp_verifier_token_count = mtp_stats_.verifier_token_count;
        return summary;
    }

    PrefixRuntimeStateSnapshot OrchestrationRunner::prefixStateProbe(
        const PrefixProbeCapturePolicy &capture_policy) const
    {
        PrefixRuntimeStateSnapshot snapshot = runner_ ? runner_->prefixStateProbe(capture_policy)
                                                      : PrefixRuntimeStateSnapshot{};
        snapshot.initialized = initialization_lifecycle_.readyForInference();
        snapshot.prefill_logits_ready = prefill_logits_ready_;
        if (capture_policy.capture_device_logical_state && snapshot.resident_condition &&
            ready_mtp_condition_ && ready_mtp_condition_->isDeviceResidentOnly())
        {
            const auto current = runner_->deviceResidentLogicalSequenceState();
            const auto &observed = *snapshot.resident_condition;
            if (!ready_mtp_condition_->valid() ||
                !samplingParamsEqual(ready_mtp_condition_->sampling_params, active_sampling_params_) ||
                !ready_mtp_condition_->resident_state->sameMailboxAs(current) ||
                observed.device != current.device ||
                observed.publication_generation != current.publication_generation ||
                observed.live_state_epoch != current.live_state_epoch)
                throw std::logic_error("Continuation diagnostics rejected a stale or foreign original ready condition");
            snapshot.resident_condition->response_disposition = ready_mtp_condition_->response_disposition;
        }
        /*
         * The heterogeneous controller's mapped durable word is the only
         * movement authority for this regime. The narrow epoch accessor also
         * preserves the child runner's device-local movement evidence.
         */
        if (snapshot.moe_runtime_movement_epoch.isLeaf())
            snapshot.moe_runtime_movement_epoch = PrefixMovementEpochSnapshot::leaf(std::max(
                snapshot.moe_runtime_movement_epoch.epoch(), moeRuntimeMovementEpoch()));
        /*
         * The child probe owns the meaning of live position. GPU runners read
         * it from the device-resident logical-state mailbox, while
         * get_position() is only a host planning mirror and is intentionally
         * allowed to lag accepted grouped publication. Overwriting the child
         * result here made a preserved sidecar appear to move main state
         * backwards and, more seriously, taught diagnostics to trust stale
         * host state over the device owner.
         */
        const MTPRuntimeConfig mtp = activeMTPRequestConfig();
        snapshot.mtp_config_enabled = mtp.enabled || static_cast<bool>(plan_.speculation);
        snapshot.mtp_bypassed = mtp_bypassed_;
        snapshot.mtp_bypass_reason = mtp_bypass_reason_;
        snapshot.mtp_draft_steps = mtp_stats_.draft_steps;
        snapshot.mtp_accepted_tokens = mtp_stats_.accepted_tokens;
        snapshot.mtp_rejected_tokens = mtp_stats_.rejected_tokens;
        snapshot.mtp_rollbacks = mtp_stats_.rollbacks;
        snapshot.mtp_bypasses = mtp_stats_.bypasses;
        snapshot.mtp_verifier_runs = mtp_stats_.verifier_runs;
        snapshot.mtp_verifier_token_count = mtp_stats_.verifier_token_count;
        snapshot.mtp_last_transaction_draft_depth =
            mtp_stats_.last_transaction_draft_depth;
        snapshot.mtp_last_transaction_emitted_token_count =
            mtp_stats_.last_transaction_emitted_token_count;
        if (runner_)
        {
            /*
             * Keep the same ownership split used by transaction planning.
             * The GPU scalar is scheduler metadata advanced from validated
             * compact publication; it is not a shadow of device KV, GDN, or
             * token state. CPU execution keeps its live position on host.
             */
            snapshot.mtp_next_condition_position =
                runner_->primaryDeviceId().is_gpu()
                    ? decode_transaction_planning_position_.value_or(-1)
                    : runner_->get_position();
        }
        snapshot.mtp_stochastic_accept_tests = mtp_stats_.stochastic_accept_tests;
        snapshot.mtp_stochastic_accepts = mtp_stats_.stochastic_accepts;
        snapshot.mtp_stochastic_residual_samples = mtp_stats_.stochastic_residual_samples;
        snapshot.mtp_stochastic_terminal_samples = mtp_stats_.stochastic_terminal_samples;
        snapshot.mtp_transaction_commits = mtp_stats_.transaction_commits;
        snapshot.mtp_transaction_rollbacks = mtp_stats_.transaction_rollbacks;
        snapshot.mtp_transaction_validation_failures =
            mtp_stats_.transaction_validation_failures;
        snapshot.mtp_unsafe_verifier_state_rejections =
            mtp_stats_.unsafe_verifier_state_rejections;
        snapshot.mtp_depth_policy_windows = mtp_stats_.depth_policy_windows;
        snapshot.mtp_depth_policy_updates = mtp_stats_.depth_policy_updates;
        snapshot.mtp_depth_policy_promotions = mtp_stats_.depth_policy_promotions;
        snapshot.mtp_depth_policy_demotions = mtp_stats_.depth_policy_demotions;
        snapshot.mtp_depth_policy_utility_returns = mtp_stats_.depth_policy_utility_returns;
        snapshot.mtp_depth_policy_utility_keeps = mtp_stats_.depth_policy_utility_keeps;
        snapshot.mtp_depth_policy_utility_probes = mtp_stats_.depth_policy_utility_probes;
        snapshot.mtp_depth_policy_observe_recommendations =
            mtp_stats_.depth_policy_observe_recommendations;
        const auto request_summary = requestRuntimeSummary();
        snapshot.mtp_current_depth = request_summary.mtp_request.current_depth;
        snapshot.mtp_min_depth = request_summary.mtp_request.min_depth;
        snapshot.mtp_max_depth = request_summary.mtp_request.max_depth;
        snapshot.prefill_chunk_schedules = prefill_chunk_stats_.schedules;
        snapshot.prefill_chunk_successful_schedules = prefill_chunk_stats_.successful_schedules;
        snapshot.prefill_chunks = prefill_chunk_stats_.chunks;
        snapshot.prefill_chunk_real_tokens = prefill_chunk_stats_.real_tokens;
        snapshot.prefill_chunk_padded_tokens = prefill_chunk_stats_.padded_tokens;
        snapshot.prefill_chunk_failures = prefill_chunk_stats_.failures;
        snapshot.prefix_request = request_summary.prefix_request;
        snapshot.mtp_request = request_summary.mtp_request;
        if (snapshot.architecture.empty() && model_ctx_)
        {
            snapshot.architecture = model_ctx_->architecture();
        }
        return snapshot;
    }

    DeviceId OrchestrationRunner::primaryDeviceId() const
    {
        return runner_ ? runner_->primaryDeviceId() : DeviceId::cpu();
    }

    // =========================================================================
    // Advanced
    // =========================================================================

    const float *OrchestrationRunner::lastLogits() const
    {
        if (!runner_ || !runner_->mainLogitsComplete())
        {
            return nullptr;
        }
        PerfStatsCollector::addCounter(
            "sampling",
            "host_logits_access",
            1.0,
            {},
            runner_->primaryDeviceId().toString(),
            {{"source", "orchestration_runner_last_logits"}});
        return runner_->logits();
    }

    void OrchestrationRunner::setStopTokens(const std::vector<int32_t> &stop_tokens)
    {
        if (hasAdmittedDSparkCPURequest())
        {
            if (stop_tokens != stop_tokens_)
                throw std::invalid_argument("DeepSeek-V4 DSpark cannot change the active request's admitted stop policy");
            return;
        }
        if (stop_tokens.size() >
            static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        {
            throw std::invalid_argument(
                "Request stop-token policy exceeds the MPI protocol's int32 count range");
        }

        /*
         * Stop recognition changes whether an MTP transaction launches another
         * sidecar. Install the policy locally before publishing it: a rejected
         * root policy must never release workers into a request with a different
         * termination contract. Once accepted, the command and its two payloads
         * form one ordered worker-loop transaction ahead of PREFILL/DECODE_STEP.
         */
        if (runner_ &&
            !runner_->configureMTPRequestStopTokens(stop_tokens))
        {
            throw std::runtime_error(
                "Inference runner rejected request stop-token policy");
        }
        stop_tokens_ = stop_tokens;

        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->rank() == mpi_coordinated_root_rank_ &&
            mpi_ctx_->world_size() > 1)
        {
            broadcastCommand(MPICommand::SET_STOP_TOKENS);
            int32_t stop_token_count = static_cast<int32_t>(stop_tokens_.size());
            mpi_ctx_->broadcast_int32(
                &stop_token_count, 1, mpi_coordinated_root_rank_);
            if (stop_token_count > 0)
            {
                mpi_ctx_->broadcast_int32(
                    stop_tokens_.data(),
                    static_cast<size_t>(stop_token_count),
                    mpi_coordinated_root_rank_);
            }
        }
    }

    bool OrchestrationRunner::hasLocalTP() const
    {
        return plan_.local_tp_devices.size() > 1;
    }

    std::shared_ptr<ITokenizer> OrchestrationRunner::tokenizer() const
    {
        return tokenizer_;
    }

    const std::string &OrchestrationRunner::architecture() const
    {
        static const std::string kEmpty;
        return model_ctx_ ? model_ctx_->architecture() : kEmpty;
    }

    const IModelContext *OrchestrationRunner::modelContextForDiagnostics() const
    {
        return model_ctx_.get();
    }

    std::shared_ptr<const MoEOverlayResidencySnapshot>
    OrchestrationRunner::expertOverlayResidencySnapshotForDiagnostics() const
    {
        return moe_expert_overlay_residency_authority_
                   ? moe_expert_overlay_residency_authority_->snapshot()
                   : nullptr;
    }

    std::optional<ModelContextReuseContract>
    OrchestrationRunner::modelContextReuseContract() const
    {
        /*
         * A reuse contract is proof emitted by a successfully initialized
         * production runner, not a generic ModelContext accessor. One ordinary
         * OrchestrationRunner owns one ModelContext per MPI rank; that model-owned
         * PreparedWeightStore may contain an exact LocalTP/GlobalTP/PP or
         * ExpertOverlay set of device handles. Cross-rank collectives do not
         * change that cardinality. The runner factory's typed authority scope is
         * the sole source of truth for configurations that instead compose a
         * multi-rank context set.
         */
        const RunnerModelAuthorityScope authority_scope =
            resolveRunnerModelAuthorityScope(config_);
        if (!initialization_lifecycle_.readyForInference() || !model_ctx_ ||
            authority_scope != RunnerModelAuthorityScope::RankLocal)
        {
            LOG_DEBUG(
                "[ModelContextReuseContract] unavailable: initialized="
                << initialization_lifecycle_.readyForInference()
                << " model=" << static_cast<bool>(model_ctx_)
                << " authority_scope="
                << (authority_scope == RunnerModelAuthorityScope::RankLocal
                        ? "rank_local"
                        : "multi_rank_set"));
            return std::nullopt;
        }
        if ((config_.moe_routed_expert_plan || moe_pipeline_topology_) &&
            requested_routed_weight_authority_identity_.empty())
        {
            LOG_DEBUG(
                "[ModelContextReuseContract] unavailable: routed plan lacks "
                "a requested weight-authority identity");
            return std::nullopt;
        }
        const auto weight_manager = model_ctx_->concreteWeightManager();
        if (!weight_manager)
            return std::nullopt;
        const auto &gates = weight_manager->lifecycleGates();
        const auto store = weight_manager->preparedWeightStoreIfInitialized();
        const auto prepared_devices = rankLocalPreparedWeightAuthorityDevices(
            plan_,
            config_.moe_routed_expert_plan,
            moe_expert_overlay_mpi_ctx_
                ? moe_expert_overlay_mpi_ctx_
                : mpi_ctx_);
        if (!gates.device_preparation_complete ||
            !gates.graph_materialization_complete || !store ||
            prepared_devices.empty())
        {
            LOG_DEBUG(
                "[ModelContextReuseContract] unavailable: device_preparation="
                << gates.device_preparation_complete
                << " graph_materialization="
                << gates.graph_materialization_complete
                << " store=" << static_cast<bool>(store)
                << " devices=" << prepared_devices.size());
            return std::nullopt;
        }
        const auto residency = moe_expert_overlay_residency_authority_ ? moe_expert_overlay_residency_authority_->snapshot() : nullptr;
        for (const DeviceId device : prepared_devices)
        {
            if (weight_manager->preparedRecordCountForDevice(device) == 0u)
            {
                if (residency && residency->valid() && residency->placement_plan &&
                    overlayDeviceNeedsNoPreparedWeights(*residency->placement_plan, residency->originalOwnerMap(), plan_.rank, device))
                    continue;
                LOG_DEBUG(
                    "[ModelContextReuseContract] unavailable: no prepared "
                    "records for "
                    << device.toString());
                return std::nullopt;
            }
        }

        /*
         * Sharing extends only model-owned lifetime. All mutable execution state
         * remains below runner_; shutdown retires it before the consumer starts.
         * The copied plan is the certificate the consumer must match.
         */
        std::shared_ptr<ModelContextReuseAuthority> reuse_authority;
        {
            std::lock_guard<std::mutex> lock(model_context_reuse_mutex_);
            if (!model_context_reuse_authority_)
            {
                model_context_reuse_authority_ =
                    std::make_shared<ModelContextReuseAuthority>();
            }
            reuse_authority = model_context_reuse_authority_;
        }
        if (reuse_authority->state() !=
            ModelContextReuseAuthority::State::RunnerExclusive)
        {
            LOG_ERROR(
                "[ModelContextReuseContract] exporter does not exclusively own the prepared model context");
            return std::nullopt;
        }

        std::shared_ptr<const MoEOverlaySealedMigrationMeasurements>
            migration_profile =
                retained_expert_overlay_migration_profile_;
        std::string migration_profile_identity =
            retained_expert_overlay_migration_profile_identity_;
        if (moe_expert_overlay_economy_calibration_)
        {
            migration_profile.reset();
            migration_profile_identity.clear();
            if (moe_expert_overlay_economy_calibration_->state() ==
                MoEOverlayEconomyCalibrationState::Complete)
            {
                const auto *sealed =
                    moe_expert_overlay_economy_calibration_
                        ->sealedMeasurements();
                if (sealed && sealed->valid() &&
                    !moe_expert_overlay_migration_profile_identity_.empty())
                {
                    migration_profile = std::make_shared<
                        const MoEOverlaySealedMigrationMeasurements>(*sealed);
                    migration_profile_identity =
                        moe_expert_overlay_migration_profile_identity_;
                }
            }
        }
        if (static_cast<bool>(migration_profile) !=
            !migration_profile_identity.empty())
        {
            LOG_ERROR(
                "[ModelContextReuseContract] migration profile and exact identity presence disagree");
            return std::nullopt;
        }
        const auto installed_memory_authority =
            weight_manager->physicalMemoryAuthority();
        if (!physical_memory_authority_ || !physical_memory_admission_ ||
            physical_memory_authority_->admission().get() !=
                physical_memory_admission_.get() ||
            !installed_memory_authority ||
            installed_memory_authority.get() !=
                physical_memory_authority_.get())
        {
            LOG_ERROR(
                "[ModelContextReuseContract] model and runner do not share one physical-memory authority");
            return std::nullopt;
        }

        return ModelContextReuseContract{
            .context = model_ctx_,
            .reuse_authority = std::move(reuse_authority),
            .reusable_execution_workspaces =
                reusable_execution_workspaces_,
            .physical_memory_authority =
                physical_memory_authority_,
            .prepared_weight_plan = plan_,
            .prepared_routed_weight_plan =
                config_.moe_routed_expert_plan
                    ? std::make_shared<const MoERoutedExpertPlacementPlan>(
                          *config_.moe_routed_expert_plan)
                    : nullptr,
            .expert_overlay_memory_admission =
                moe_expert_overlay_memory_admission_,
            .pipeline_prepared_plan = moe_pipeline_prepared_plan_,
            .routed_weight_authority_identity =
                requested_routed_weight_authority_identity_,
            .expert_overlay_migration_profile =
                std::move(migration_profile),
            .expert_overlay_migration_profile_identity =
                std::move(migration_profile_identity),
        };
    }

    ModelContextReuseStatus
    OrchestrationRunner::modelContextReuseStatus() const
    {
        /*
         * Every field is owned by the runner's typed admission lifecycle. No
         * telemetry snapshot, timing heuristic, or caller cache-hit claim is
         * consulted. The shared authority generation advances only after a
         * completed Sealing -> Reusable -> RunnerExclusive handoff.
         */
        return {
            .imported_contract =
                imported_model_context_reuse_authority_,
            .prepared_weight_plan_validated =
                retained_prepared_weight_plan_validated_,
            .prepared_entry_count = retained_prepared_entry_count_,
            .authority_generation =
                imported_model_context_reuse_authority_ &&
                        model_context_reuse_authority_
                    ? model_context_reuse_authority_->generation()
                    : 0u,
        };
    }

    // =========================================================================
    // Error Handling
    // =========================================================================

    bool OrchestrationRunner::setError(const std::string &error)
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        last_error_ = error;
        LOG_ERROR(error);
        return false;
    }

    // =========================================================================
    // Snapshot API
    // =========================================================================

    void OrchestrationRunner::enableSnapshotCapture(const std::string &output_dir)
    {
        request_state_clean_ = false;
        snapshot_combined_cache_.clear();
        snapshot_capture_setup_.mode = SnapshotCaptureSetup::Mode::Enabled;
        snapshot_capture_setup_.output_directory = output_dir;
        if (runner_)
        {
            /* Keep the delegated runner aligned with the one retained policy. */
            runner_->setSnapshotCaptureFilter(snapshot_capture_setup_.filter);
            runner_->enableSnapshotCapture(output_dir);
        }
    }

    void OrchestrationRunner::setSnapshotCaptureFilter(const std::vector<std::string> &keys)
    {
        snapshot_capture_setup_.filter = keys;
        if (runner_)
        {
            runner_->setSnapshotCaptureFilter(keys);
        }
    }

    bool OrchestrationRunner::setOrdinaryTerminalProjectionCapacity(
        OrdinaryTerminalProjectionCapacity capacity)
    {
        // A precompiled plan is already immutable; its caller supplies demand
        // through RuntimeConfig before construction, never by editing children.
        if (plan_built_ || initialization_lifecycle_.admissionComplete() || runner_)
            return setError("Ordinary terminal projection capacity must be declared before plan compilation and model admission");
        ordinary_terminal_projection_setup_ = capacity;
        return true;
    }

    bool OrchestrationRunner::setSnapshotMemoryCapacity(
        GraphSnapshotMemoryCapacity capacity)
    {
        if (initialization_lifecycle_.admissionComplete() || runner_)
        {
            return setError(
                "Graph snapshot memory capacity must be declared before runner initialization");
        }
        if (!capacity.valid())
        {
            return setError(
                "Graph snapshot memory capacity must contain positive per-accelerator bytes");
        }
        // Freeze optional diagnostic topology at the same setup boundary as
        // its reference inventory. MemoryPlanner prices cache banks from model
        // geometry; the parity caller must not guess those physical bytes.
        if (debugEnv().attention.debug_effective_kv_snapshot)
        {
            capacity.effective_kv = GraphSnapshotMemoryCapacity::EffectiveKV{
                .layer = debugEnv().attention.debug_effective_kv_snapshot_layer};
        }
        snapshot_capture_setup_.memory_capacity = capacity;
        return true;
    }

    bool OrchestrationRunner::prepareInactiveSnapshotCapture(
        const std::string &output_dir)
    {
        if (initialization_lifecycle_.admissionComplete() || runner_)
        {
            return setError(
                "Prepared-inactive snapshot topology must be declared before runner initialization");
        }
        snapshot_combined_cache_.clear();
        snapshot_capture_setup_.mode =
            SnapshotCaptureSetup::Mode::PreparedInactive;
        snapshot_capture_setup_.output_directory = output_dir;
        prepared_inactive_snapshot_capture_ready_ = false;
        return true;
    }

    bool OrchestrationRunner::activatePreparedSnapshotCapture()
    {
        if (!initialization_lifecycle_.readyForInference() || !runner_ ||
            snapshot_capture_setup_.mode !=
                SnapshotCaptureSetup::Mode::PreparedInactive ||
            !prepared_inactive_snapshot_capture_ready_)
        {
            return setError(
                "Snapshot activation requires a setup-certified prepared-inactive diagnostic family");
        }

        request_state_clean_ = false;
        snapshot_combined_cache_.clear();
        runner_->setSnapshotCaptureFilter(snapshot_capture_setup_.filter);
        runner_->enableSnapshotCapture(
            snapshot_capture_setup_.output_directory);

        /*
         * This call is a readiness assertion, not a materialization request. Each
         * leaf must recognize the stable snapshot identity and return before any
         * coordinator, capture stream, or executable is touched.
         */
        if (!materializeCurrentServingGraphFamilyVariantWithoutLaunch())
            return false;

        snapshot_capture_setup_.mode = SnapshotCaptureSetup::Mode::Enabled;
        PerfStatsCollector::addCounter(
            "forward_graph",
            "prepared_snapshot_family_activations",
            1.0,
            "diagnostic_transition",
            runner_->primaryDeviceId().toString(),
            {{"capture", "false"},
             {"instantiation", "false"},
             {"active_variant", "diagnostic"}});
        return true;
    }

    void OrchestrationRunner::disableSnapshotCapture()
    {
        request_state_clean_ = false;
        snapshot_combined_cache_.clear();
        snapshot_capture_setup_.mode = SnapshotCaptureSetup::Mode::Disabled;
        snapshot_capture_setup_.output_directory.clear();
        prepared_inactive_snapshot_capture_ready_ = false;
        if (runner_)
        {
            runner_->disableSnapshotCapture();
        }
    }

    void OrchestrationRunner::clearSnapshots()
    {
        request_state_clean_ = false;
        snapshot_combined_cache_.clear();
        if (runner_)
        {
            runner_->clearSnapshots();
        }
    }

    const float *OrchestrationRunner::getSnapshot(const std::string &key, size_t &out_size) const
    {
        if (runner_)
        {
            if (const auto *rank = dynamic_cast<const RankOrchestrator *>(runner_.get()))
            {
                TPSnapshot tp_snapshot = rank->getTPSnapshot(key);
                if (tp_snapshot.mode == SnapshotShardingMode::UNKNOWN &&
                    tp_snapshot.tp_degree > 1 &&
                    !tp_snapshot.device_data.empty())
                {
                    LOG_ERROR("[OrchestrationRunner] Refusing to return TP snapshot '" << key
                                                                                      << "' because its sharding mode is UNKNOWN. "
                                                                                         "Add the snapshot key to the model schema or a runtime "
                                                                                         "sharding override before comparing multi-device output.");
                    out_size = 0;
                    return nullptr;
                }

                size_t combined_size = 0;
                const float *combined = tp_snapshot.getCombinedData(combined_size);
                if (combined && combined_size > 0)
                {
                    auto &cache = snapshot_combined_cache_[key];
                    cache.assign(combined, combined + combined_size);
                    out_size = cache.size();
                    return cache.data();
                }
                if (tp_snapshot.tp_degree > 1 && !tp_snapshot.device_data.empty())
                {
                    std::ostringstream geometry;
                    for (const auto &participant : tp_snapshot.device_data)
                    {
                        if (geometry.tellp() > 0)
                            geometry << ',';
                        geometry << "{tp_index=" << participant.device_index
                                 << ",rows=" << participant.rows
                                 << ",cols=" << participant.cols
                                 << ",elements=" << participant.data.size()
                                 << '}';
                    }
                    LOG_ERROR("[OrchestrationRunner] Failed to combine TP snapshot '" << key
                                                                                    << "' with mode "
                                                                                    << shardingModeToString(tp_snapshot.mode)
                                                                                    << " (tp_degree=" << tp_snapshot.tp_degree
                                                                                    << ",published=" << tp_snapshot.device_data.size()
                                                                                    << ",geometry=[" << geometry.str()
                                                                                    << "]). Refusing to fall back to a single participant view."
                                                                                    << rank->describeFailedMirroredMTPState());
                    out_size = 0;
                    return nullptr;
                }
            }
            return runner_->getSnapshot(key, out_size);
        }
        out_size = 0;
        return nullptr;
    }

    SnapshotInfo OrchestrationRunner::getSnapshotWithShape(const std::string &key) const
    {
        return runner_ ? runner_->getSnapshotWithShape(key) : SnapshotInfo{};
    }

    std::vector<std::string> OrchestrationRunner::getSnapshotKeys() const
    {
        if (runner_)
        {
            return runner_->getSnapshotKeys();
        }
        return {};
    }

    // =========================================================================
    // Profiling
    // =========================================================================

    const GraphExecutorStats *OrchestrationRunner::executorStats() const
    {
        if (runner_)
        {
            return runner_->executorStats();
        }
        return nullptr;
    }

    void OrchestrationRunner::resetExecutorStats()
    {
        if (runner_)
        {
            runner_->resetExecutorStats();
        }
    }

    void OrchestrationRunner::resetUnderlyingRunnerRequestState(const char *reason)
    {
        if (!runner_)
            return;

        LOG_DEBUG("[OrchestrationRunner] Resetting underlying runner request-owned inference state"
                  << (reason && reason[0] ? std::string(" for ") + reason : std::string{}));
        runner_->resetInferenceState(
            InferenceStateResetRequest::requestBoundary(reason));
    }

    void OrchestrationRunner::retireMTPRequestContinuationState()
    {
        /*
         * Clear lease-bearing values before their host companions. Although no
         * caller can observe this synchronous transition halfway through, this
         * order makes the performance-critical backend event lifetime explicit
         * to readers and to custom shared-pointer deleters.
         */
        ready_mtp_condition_.reset();
        pending_mtp_condition_resident_state_.reset();
        prelaunched_mtp_first_sidecar_resident_state_.reset();

        pending_mtp_condition_token_.reset();
        pending_mtp_condition_params_.reset();
        prelaunched_mtp_first_sidecar_params_.reset();
        prefill_logits_ready_ = false;
        decode_transaction_planning_position_.reset();
        cpu_mtp_prompt_suffix_controller_.reset();
    }

    /**
     * @brief Publish the continuation-authoritative sparse generation for this request.
     *
     * Every ExpertOverlay graph, including a rank-local GPU/CPU topology, uses
     * one typed request identity. Cross-rank peers receive that identity at the
     * synchronized lifecycle boundary; rank-local participants receive it
     * directly from this runner. Independent graph capture/cache lifetimes may
     * never invent stage-local identities.
     */
    bool OrchestrationRunner::publishMoEOverlayCollectiveRequestGeneration(
        const char *reason)
    {
        const auto overlay_context =
            moe_expert_overlay_mpi_ctx_ ? moe_expert_overlay_mpi_ctx_ : mpi_ctx_;
        const auto request_authority = resolveMoEOverlayRequestAuthorityRank(
            config_.moe_routed_expert_plan,
            moe_pipeline_prepared_plan_,
            overlay_context);
        if (!request_authority)
        {
            return true;
        }
        if (!runner_)
        {
            return setError(
                "MoE ExpertOverlay has no runner for collective "
                "generation publication");
        }
        const int authority_rank = *request_authority;
        if (authority_rank < 0 || authority_rank >= overlay_context->world_size())
        {
            return setError(
                "MoE ExpertOverlay resolved an invalid continuation "
                "rank for collective-generation publication");
        }

        /*
         * The continuation rank is the sole authority for this value.  The
         * other ranks retain only the exact generation it publishes; they do
         * not advance a local counter and hope that independent request/cache
         * lifecycles happened to remain aligned.
         *
         * IMPIContext exposes a typed int32 broadcast.  Two words preserve the
         * complete uint64_t identity instead of truncating a long-running
         * serving process's request epoch.  Both ranks execute this only at a
         * synchronized initialization or request-reset boundary, never from
         * the captured inference hot path.
         */
        std::array<int32_t, 2> generation_wire{};
        if (overlay_context->rank() == authority_rank)
        {
            if (request_epoch_ == std::numeric_limits<uint64_t>::max())
            {
                return setError(
                    "Distributed MoE ExpertOverlay request-generation counter "
                    "overflowed");
            }

            const uint64_t authority_generation = request_epoch_ + 1;
            generation_wire[0] = static_cast<int32_t>(
                static_cast<uint32_t>(authority_generation));
            generation_wire[1] = static_cast<int32_t>(
                static_cast<uint32_t>(authority_generation >> 32));
        }
        if (overlay_context->world_size() > 1)
        {
            overlay_context->broadcast_int32(
                generation_wire.data(),
                generation_wire.size(),
                authority_rank);
        }
        const uint64_t generation_id =
            static_cast<uint64_t>(static_cast<uint32_t>(generation_wire[0])) |
            (static_cast<uint64_t>(static_cast<uint32_t>(generation_wire[1])) << 32);
        if (generation_id == 0)
        {
            return setError(
                "MoE ExpertOverlay continuation authority published "
                "an invalid zero collective generation");
        }
        // Keep a received mirror for lifecycle diagnostics only.  The source
        // of truth remains the continuation rank and is re-published at every
        // request boundary.
        request_epoch_ = generation_id - 1;
        moe_overlay_collective_generation_id_ = generation_id;
        if (!runner_->setMoEOverlayCollectiveRequestGeneration(generation_id))
        {
            return setError(
                "MoE ExpertOverlay runner rejected continuation-authoritative "
                "collective request generation");
        }

        PerfStatsCollector::recordOrderedSequenceStep(
            "forward_graph",
            "moe_overlay_collective_request_generation_sequence",
            {generation_id},
            "request_lifecycle",
            {},
            {{"authority",
              overlay_context->world_size() > 1
                  ? "continuation_root_rank"
                  : "rank_local_continuation_runner"},
             {"authority_rank", std::to_string(authority_rank)},
             {"immutable_until_request_reset", "true"}});
        PerfStatsCollector::addCounter(
            "forward_graph",
            "moe_overlay_collective_request_generation",
            1.0,
            "request_lifecycle",
            {},
            {{"authority",
              overlay_context->world_size() > 1
                  ? "continuation_root_rank"
                  : "rank_local_continuation_runner"},
             {"authority_rank", std::to_string(authority_rank)},
             {"reason", reason && reason[0] ? reason : "unspecified"},
             {"immutable_until_request_reset", "true"}});
        return true;
    }

    /**
     * @brief Advance the distributed request generation after a complete reset boundary.
     */
    bool OrchestrationRunner::advanceMoEOverlayCollectiveRequestGeneration(
        const char *reason)
    {
        const auto overlay_context =
            moe_expert_overlay_mpi_ctx_ ? moe_expert_overlay_mpi_ctx_ : mpi_ctx_;
        const auto request_authority = resolveMoEOverlayRequestAuthorityRank(
            config_.moe_routed_expert_plan,
            moe_pipeline_prepared_plan_,
            overlay_context);
        const bool distributed_overlay =
            request_authority && overlay_context &&
            overlay_context->world_size() > 1;
        const bool is_authority_rank =
            distributed_overlay &&
            overlay_context->rank() == *request_authority;

        if ((!distributed_overlay || is_authority_rank) &&
            request_epoch_ >= std::numeric_limits<uint64_t>::max() - 1)
        {
            return setError(
                "Distributed MoE ExpertOverlay request-generation counter "
                "overflowed before request reset");
        }

        if (!distributed_overlay || is_authority_rank)
        {
            // Only the continuation rank advances the source counter. Remote
            // ranks receive the resulting generation in publish... below.
            ++request_epoch_;
        }
        return publishMoEOverlayCollectiveRequestGeneration(reason);
    }

    int OrchestrationRunner::sampleGreedyOnDevice()
    {
        if (runner_)
        {
            return runner_->sampleGreedyOnDevice();
        }
        return -1;
    }

    int OrchestrationRunner::sampleOnDevice(const SamplingParams &params)
    {
        if (runner_)
        {
            return runner_->sampleOnDevice(params);
        }
        return -1;
    }

    bool OrchestrationRunner::waitForLastInferenceCompletionForBenchmark()
    {
        if (!runner_)
        {
            LOG_ERROR("[OrchestrationRunner] Benchmark transaction-completion boundary has no inference runner");
            return false;
        }
        return runner_->waitForLastInferenceCompletionForBenchmark();
    }

    InferenceMeasurementReadiness
    OrchestrationRunner::internalInferencePreparationReadiness() const
    {
        InferenceMeasurementReadiness overlay_readiness;
        InferenceMeasurementReadiness stage_readiness;
        for (const auto &binding : moe_pipeline_stage_bindings_)
            if (const auto &owner = binding->owners().host_maintenance; owner)
            {
                if (!owner->service()) return {.state = InferenceMeasurementReadinessState::Failed,
                    .owner = "cpu_pipeline_host_maintenance", .phase = "unprepared",
                    .diagnostic = "CPU pipeline maintenance has no prepared service"};
                const auto observed = owner->service()->measurementReadiness();
                if (observed.failed()) return observed;
                if (!observed.ready()) stage_readiness = observed;
            }
        if (!stage_readiness.ready()) return stage_readiness;
        if (moe_expert_overlay_maintenance_service_ &&
            moe_overlay_device_controller_graph_service_)
        {
            return {
                .state = InferenceMeasurementReadinessState::Failed,
                .owner = "expert_overlay",
                .phase = "duplicate_authority",
                .diagnostic = "Host and device ExpertOverlay maintenance authorities are both live",
            };
        }
        if (moe_expert_overlay_maintenance_service_)
        {
            overlay_readiness =
                moe_expert_overlay_maintenance_service_
                    ->measurementReadiness();
        }
        else if (moe_overlay_device_controller_graph_service_)
        {
            overlay_readiness =
                moe_overlay_device_controller_graph_service_
                    ->measurementReadiness();
        }
        if (overlay_readiness.failed() || !overlay_readiness.ready())
            return overlay_readiness;
        return overlay_readiness;
    }

    InferenceReadiness OrchestrationRunner::inferenceReadiness() const
    {
        if (!runner_)
        {
            return {
                .state = InferenceReadinessState::Failed,
                .diagnostic =
                    "Inference readiness requested before runner initialization",
            };
        }

        const InferenceReadiness runner_readiness =
            runner_->inferenceReadiness();
        if (!runner_readiness.ready())
            return runner_readiness;

        const InferenceMeasurementReadiness internal =
            internalInferencePreparationReadiness();
        if (internal.failed())
        {
            std::string diagnostic = internal.diagnostic;
            if (diagnostic.empty())
                diagnostic = "Internal inference preparation failed";
            if (!internal.phase.empty())
                diagnostic += " (phase=" + internal.phase + ')';
            return {
                .state = InferenceReadinessState::Failed,
                .diagnostic = std::move(diagnostic),
            };
        }
        if (!internal.ready())
        {
            return {
                .state = InferenceReadinessState::Preparing,
                .diagnostic = {},
            };
        }
        return {};
    }

    bool OrchestrationRunner::prepareForInference()
    {
        std::lock_guard<std::mutex> preparation_lock(
            inference_preparation_mutex_);

        const InferenceReadiness initial = inferenceReadiness();
        if (initial.ready())
            return true;
        if (initial.failed())
            return setError(initial.diagnostic);
        if (!runner_)
        {
            return setError(
                "Inference preparation requires an initialized runner");
        }
        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->world_size() > 1 &&
            mpi_ctx_->rank() != mpi_coordinated_root_rank_)
        {
            return setError(
                "Only the coordinated request authority may drive inference preparation");
        }

        std::optional<InferenceMeasurementReadiness> last_report;

        while (true)
        {
            const InferenceMeasurementReadiness readiness =
                internalInferencePreparationReadiness();
            if (readiness.ready())
            {
                LOG_INFO(
                    "Inference topology preparation complete: owner="
                    << (readiness.owner.empty() ? "runtime" : readiness.owner)
                    << " work=" << readiness.completed_work_units << '/'
                    << readiness.required_work_units
                    << " synthetic_inference=false");
                return inferenceReadiness().ready();
            }
            if (readiness.failed())
            {
                std::string message =
                    "Internal inference preparation failed";
                if (!readiness.phase.empty())
                    message += " during " + readiness.phase;
                if (!readiness.diagnostic.empty())
                    message += ": " + readiness.diagnostic;
                return setError(std::move(message));
            }
            if (readiness.required_work_units == 0u)
            {
                return setError(
                    "Internal inference preparation reported an unbounded calibration corpus");
            }

            if (!last_report || readiness.crossedProgressMilestone(*last_report))
            {
                LOG_INFO(
                    "Preparing inference runtime: owner=" << readiness.owner
                    << " phase=" << readiness.phase << " work="
                    << readiness.completed_work_units << '/'
                    << readiness.required_work_units);
                last_report = readiness;
            }

            if (readiness.inference_requested ||
                readiness.requested_workload !=
                    InferenceMeasurementWorkloadKind::None ||
                readiness.inference_request_generation != 0u)
            {
                return setError(
                    "Inference topology preparation attempted to request synthetic inference");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    void OrchestrationRunner::setSkipLogitsGatherDecode(bool skip)
    {
        request_state_clean_ = false;
        skip_decode_logits_ = skip;
        // Broadcast to worker ranks
        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->rank() == mpi_coordinated_root_rank_ &&
            mpi_ctx_->world_size() > 1)
        {
            broadcastCommand(MPICommand::SKIP_LOGITS_DECODE);
            int32_t val = skip ? 1 : 0;
            mpi_ctx_->broadcast_int32(
                &val, 1, mpi_coordinated_root_rank_);
        }

        if (runner_)
        {
            runner_->setSkipLogitsGatherDecode(skip);
        }
    }

    void OrchestrationRunner::setSkipLogitsGatherPrefill(bool skip)
    {
        request_state_clean_ = false;
        if (runner_)
        {
            runner_->setSkipLogitsGatherPrefill(skip);
        }
    }

    void OrchestrationRunner::setSuppressTimeline(bool suppress)
    {
        if (runner_)
        {
            runner_->setSuppressTimeline(suppress);
        }
    }

    void OrchestrationRunner::setAccumulatePrefill(bool accumulate)
    {
        request_state_clean_ = false;
        if (runner_)
        {
            runner_->setAccumulatePrefill(accumulate);
        }
    }

    void OrchestrationRunner::flushStageTimeline()
    {
        if (runner_)
        {
            runner_->flushStageTimeline();
        }
        MoEExpertOverlayProfiler::flush();
    }

    bool OrchestrationRunner::hasAdmittedDSparkCPURequest() const noexcept
    {
        if (!plan_.speculation) return false;
        const auto *native = dynamic_cast<const DeviceGraphOrchestrator *>(runner_.get());
        return native && primaryDeviceId().is_cpu() && native->hasAdmittedDSparkCPURequest();
    }

    void OrchestrationRunner::requireDSparkRequestSampling(const SamplingParams &sampling) const
    {
        if (!plan_.speculation || (!dspark_cpu_requirements_ && dspark_cuda_requirements_.empty()))
            throw std::logic_error("DeepSeek-V4 DSpark sampling requires the original admitted pair");
        // The CPU target applies the ordinary sampler's complete law.
        if (dspark_cpu_requirements_)
        {
            if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.f || sampling.top_k < 0 ||
                !(sampling.top_p > 0.f && sampling.top_p <= 1.f) ||
                (!sampling.is_greedy() && plan_.speculation->verification() != MTPVerifyMode::SpeculativeSampling))
                throw std::invalid_argument("DeepSeek-V4 speculation: sampling parameters are invalid, or --mtp-verify-mode "
                    "greedy excludes sampled requests");
            return;
        }
        const int targetSupport = std::min(sampling_math::kMaxTopK, dspark_cuda_requirements_.front()->weights().manifest().block().vocab);
        if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.f ||
            !(sampling.top_p > 0.f && sampling.top_p <= 1.f) || sampling.top_k < 0 ||
            (sampling.dry_multiplier != 0.f && sampling.dry_penalty_last_n != 0) ||
            (!sampling.is_greedy() && (plan_.speculation->verification() != MTPVerifyMode::SpeculativeSampling ||
                sampling.top_k > targetSupport)))
            throw std::invalid_argument("DeepSeek-V4 speculation on CUDA supports greedy and sampled requests with top-p and top-k up to " +
                std::to_string(targetSupport) + " or none, with presence, frequency and repetition penalties, but not DRY");
    }

    void OrchestrationRunner::setSamplingParams(const SamplingParams &params)
    {
        if (plan_.speculation)
        {
            if (hasAdmittedDSparkCPURequest())
                throw std::invalid_argument("DeepSeek-V4 DSpark sampling policy can change only after request retirement");
            requireDSparkRequestSampling(params);
        }
        if (!std::isfinite(params.repetition_penalty) || params.repetition_penalty <= 0.0f)
            throw std::invalid_argument("repetition_penalty must be positive and finite");
        // Reject unsupported laws before an MPI command or any retained request
        // mutation. A failed admission must leave the previous law intact.
        if (runner_)
            requireSupportedMTPSamplingRequest(runner_->primaryDeviceId(), activeMTPRequestConfig(), params);

        SamplingParams effective = params;
        // Broadcast to worker ranks
        if (mpi_coordinated_mode_ && mpi_ctx_ &&
            mpi_ctx_->rank() == mpi_coordinated_root_rank_ &&
            mpi_ctx_->world_size() > 1)
        {
            // Unseeded stochastic requests (seed == 0, temperature > 0) must
            // resolve fresh per-request entropy ONCE on root so every MPI rank
            // installs the identical non-zero seed instead of independently
            // seeding Sampler(0) from std::random_device and diverging on draft
            // tokens / per-hop stopping depths. Keep the resolved seed within
            // 23-bit exact float range so params_buf[3] is lossless.
            if (!effective.is_greedy() && effective.seed == 0)
            {
                std::random_device rd;
                const uint32_t resolved = 1u + (static_cast<uint32_t>(rd()) & 0x7FFFFFu);
                effective.seed = static_cast<uint64_t>(resolved);
            }
            broadcastCommand(MPICommand::SET_SAMPLING);
            float params_buf[7] = {
                effective.temperature,
                effective.top_p,
                static_cast<float>(effective.top_k),
                static_cast<float>(effective.seed),
                effective.presence_penalty,
                effective.frequency_penalty,
                effective.repetition_penalty};
            mpi_ctx_->broadcast(
                params_buf, 7, mpi_coordinated_root_rank_);
        }

        // Depth observations belong to one sampling law. A long-lived service
        // may alternate stochastic and argmax requests over the same retained
        // graph family; the new specialization must not reuse the old controller.
        if (active_sampling_params_.is_greedy() != effective.is_greedy())
            mtp_depth_controller_.reset();
        active_sampling_params_ = effective;
        generation_request_seeds_.reset();
        // Reset token history and deterministic RNG for a new conversation/request.
        sampler_ = Sampler(effective.seed);
        if (runner_ &&
            !runner_->configureMTPRequestPenaltyPolicy(
                MTPRequestPenaltyPolicy{
                    .presence_penalty = effective.presence_penalty,
                    .frequency_penalty = effective.frequency_penalty,
                    .repetition_penalty = effective.repetition_penalty,
                }))
        {
            throw std::runtime_error(
                "Inference runner rejected request penalty policy");
        }
    }

    SamplingParams OrchestrationRunner::getRecommendedSamplingParams(ThinkingMode mode) const
    {
        return model_generation_policy_.forMode(mode);
    }

    std::string OrchestrationRunner::getStopThinkingPrompt() const
    {
        return stop_thinking_prompt_;
    }

    ToolCallFormat OrchestrationRunner::getToolCallFormat() const
    {
        return tool_call_format_;
    }

    // =========================================================================
    // MPI Worker Loop (non-root ranks in server mode)
    // =========================================================================

    void OrchestrationRunner::broadcastCommand(MPICommand cmd)
    {
        if (!mpi_coordinated_mode_ || !mpi_ctx_ || mpi_ctx_->world_size() <= 1)
            return;

        if (mpi_ctx_->rank() != mpi_coordinated_root_rank_)
        {
            LLAMINAR_UNREACHABLE(
                "Only the coordinated root may publish an MPI worker command");
        }
        if (mpi_worker_command_lifecycle_ !=
            MPIWorkerCommandLifecycle::AcceptingCommands)
        {
            LLAMINAR_UNREACHABLE(
                "Cannot publish an MPI worker command after terminal SHUTDOWN");
        }

        int32_t tag = static_cast<int32_t>(cmd);
        mpi_ctx_->broadcast_int32(
            &tag, 1, mpi_coordinated_root_rank_);
    }

    bool OrchestrationRunner::yieldMPIWorkersForRetainedRunner()
    {
        if (!mtpRequestPolicyTransitionIsIdle())
        {
            return setError(
                "Cannot yield an MPI worker session until all request-owned state is reset");
        }
        if (mpi_worker_command_lifecycle_ !=
            MPIWorkerCommandLifecycle::AcceptingCommands)
        {
            return setError(
                "MPI worker session yield requires an accepting command channel");
        }

        if (mpi_ctx_ && mpi_ctx_->world_size() > 1)
        {
            if (!mpi_coordinated_mode_)
            {
                return setError(
                    "Multi-rank retained-runner yield requires coordinated mode");
            }
            if (mpi_ctx_->rank() != mpi_coordinated_root_rank_)
            {
                return setError(
                    "Only the coordinated root may publish a retained-runner yield");
            }
            broadcastCommand(MPICommand::YIELD_RETAINED_RUNNER);
        }

        /* The command is ordered after the preceding CLEAR_CACHE broadcast.
         * Followers cannot observe this edge until their own request reset has
         * completed, so no extra barrier or host synchronization is needed. */
        mpi_worker_command_lifecycle_ =
            MPIWorkerCommandLifecycle::YieldedRetainedRunner;
        PerfStatsCollector::addCounter(
            "orchestration",
            "retained_runner_session_yields",
            1.0,
            "request_teardown",
            runner_ ? runner_->primaryDeviceId().toString() : std::string{},
            {{"request_state", "reset"},
             {"model_state", "retained"}});
        return true;
    }

    void OrchestrationRunner::shutdownMPIWorkers()
    {
        /*
         * This is the terminal admission boundary even when the topology has
         * no remote command follower. Single-rank ExpertOverlay still owns a
         * background maintenance service whose final published bank must pass
         * its reader grace period and recycle its bootstrap slots while graph
         * diagnostics remain alive. Treating this branch as a no-op strands
         * that retirement until object destruction and makes terminal evidence
         * depend on MPI cardinality.
         */
        if (!mpi_ctx_ || mpi_ctx_->world_size() <= 1)
        {
            if (mpi_worker_command_lifecycle_ ==
                MPIWorkerCommandLifecycle::ShutdownPublished)
            {
                return;
            }
            mpi_worker_command_lifecycle_ =
                MPIWorkerCommandLifecycle::ShutdownPublished;
            shutdownMoEExpertOverlayResidencyMaintenance(
                MoEOverlayMaintenanceDrainIntent::TerminalContextSeal);
            return;
        }

        if (mpi_ctx_->rank() != mpi_coordinated_root_rank_)
        {
            LLAMINAR_UNREACHABLE(
                "Only the coordinated root may close the MPI worker loop");
        }

        // The first shutdown releases worker ranks from their blocking command
        // receive.  Re-broadcasting after that point has no receiver and would
        // deadlock, so shutdown is deliberately idempotent at the protocol
        // boundary rather than relying on each caller to remember cleanup.
        if (mpi_worker_command_lifecycle_ ==
            MPIWorkerCommandLifecycle::ShutdownPublished)
        {
            return;
        }

        /*
         * SHUTDOWN closes new inference admission; it does not destroy
         * maintenance. Every worker handles the command by entering the same
         * topology-wide drain that the root enters immediately below. No rank
         * may enter a controller barrier while a peer is still blocked in this
         * command broadcast, which would mismatch Barrier against Bcast and
         * deadlock teardown after an otherwise successful request.
         */
        // A session over all ranks needs them to end. Its owner may live longer than the command loop.
        if (serving_leader_) endServingBatch();
        LOG_DEBUG("[MPI] Coordinated root rank "
                  << mpi_coordinated_root_rank_
                  << " publishing SHUTDOWN before the collective maintenance drain");
        broadcastCommand(MPICommand::SHUTDOWN);
        mpi_worker_command_lifecycle_ =
            MPIWorkerCommandLifecycle::ShutdownPublished;
        shutdownMoEExpertOverlayResidencyMaintenance(
            MoEOverlayMaintenanceDrainIntent::TerminalContextSeal);
    }

    void OrchestrationRunner::abortMPIWorkers(const std::string& reason)
    {
        if (mpi_ctx_ && mpi_ctx_->world_size() > 1 &&
            mpi_ctx_->rank() != mpi_coordinated_root_rank_)
        {
            terminateFailedMPIWorkerCommand("coordinated cancellation", reason);
        }
        shutdownMPIWorkers();
    }

    [[noreturn]] void OrchestrationRunner::terminateFailedMPIWorkerCommand(
        const char *command,
        const std::string &reason)
    {
        const int rank = mpi_ctx_ ? mpi_ctx_->rank() : -1;
        const std::string diagnostic =
            "[MPIWorkerLoop] rank " + std::to_string(rank) +
            " failed coordinated " + command + " command: " +
            (reason.empty() ? "no failure detail was recorded" : reason) +
            "; aborting because further collective order is indeterminate";
        LOG_ERROR(diagnostic);

        /*
         * A coordinated fatal error is precisely where participant-local
         * timings are most useful.  MPI_Abort bypasses ordinary runner
         * teardown, so publish the already-collected, rank-qualified evidence
         * before terminating the communicator. This performs no recovery and
         * cannot alter collective order; it only preserves diagnostics when
         * the caller explicitly configured a PerfStats artifact.
         */
        (void)PerfStatsCollector::flushFromEnv();

        // A real worker cannot safely receive another root command after a
        // graph-stage failure: a peer may already be waiting in a sparse MoE
        // all-gather or a TP collective that this rank will never enter.
        // MPI_Abort terminates every participant in this communicator promptly.
        if (mpi_ctx_)
        {
            const MPI_Comm communicator = mpi_ctx_->communicator();
            if (communicator != MPI_COMM_NULL)
            {
                const int abort_status = MPI_Abort(communicator, EXIT_FAILURE);
                LOG_ERROR("[MPIWorkerLoop] MPI_Abort unexpectedly returned with status "
                          << abort_status << "; terminating this worker directly");
                std::abort();
            }
        }

        // Scripted contexts intentionally have no live communicator. Throwing
        // preserves the same non-returning contract while making the invariant
        // observable in a device-free unit test.
        throw std::runtime_error(diagnostic);
    }

    void OrchestrationRunner::runMPIWorkerLoop()
    {
        if (!mpi_ctx_ || mpi_ctx_->rank() == mpi_coordinated_root_rank_)
        {
            LOG_WARN("[MPIWorkerLoop] Should only be called on worker ranks");
            return;
        }

        LOG_DEBUG("[MPIWorkerLoop] Rank " << mpi_ctx_->rank()
                                          << " entering worker loop");

        const auto notifyHostOverlayMaintenance =
            [this](const char *command, uint64_t committed_tokens)
        {
            /*
             * The coordinated root calls maybeApplyMoERebalance() at the same
             * committed request boundaries. Host-authoritative ExpertOverlay
             * maintenance is process-local, so a worker wakes that service at
             * its existing command boundary. The topology-wide device
             * controller is deliberately excluded: a hosted follower wakes it
             * from each authenticated transaction ticket, while a non-hosted
             * path receives continuation progress in the next inference payload.
             */
            if (!moe_expert_overlay_maintenance_service_ ||
                committed_tokens == 0u)
                return;
            if (!maybeApplyMoERebalance(committed_tokens))
            {
                terminateFailedMPIWorkerCommand(
                    command,
                    lastError().empty()
                        ? "ExpertOverlay maintenance notification failed"
                        : lastError());
            }
        };

        while (true)
        {
            // Wait for a command from the coordinated root.
            int32_t tag = 0;
            mpi_ctx_->broadcast_int32(
                &tag, 1, mpi_coordinated_root_rank_);
            auto cmd = static_cast<MPICommand>(tag);
            if (traceChatGeneratedTokensEnabled())
            {
                LOG_INFO("[MPIWorkerLoop] rank " << mpi_ctx_->rank()
                                                 << " received command tag " << tag);
            }

            switch (cmd)
            {
            case MPICommand::CLEAR_CACHE:
            {
                clearCache();
                break;
            }

            case MPICommand::PURGE_PREFIX_CACHE:
            {
                if (!purgePrefixCache())
                {
                    terminateFailedMPIWorkerCommand(
                        "PURGE_PREFIX_CACHE",
                        lastError().empty()
                            ? "Reusable prefix-cache purge failed"
                            : lastError());
                }
                break;
            }

            case MPICommand::SET_SAMPLING:
            {
                // Receive sampling params
                float params_buf[7]; // temperature, top_p, top_k, seed, penalties
                mpi_ctx_->broadcast(
                    params_buf, 7, mpi_coordinated_root_rank_);
                SamplingParams sp;
                sp.temperature = params_buf[0];
                sp.top_p = params_buf[1];
                sp.top_k = static_cast<int>(params_buf[2]);
                sp.seed = static_cast<uint64_t>(params_buf[3]);
                sp.presence_penalty = params_buf[4];
                sp.frequency_penalty = params_buf[5];
                sp.repetition_penalty = params_buf[6];
                setSamplingParams(sp);
                break;
            }

            case MPICommand::SET_STOP_TOKENS:
            {
                int32_t stop_token_count = 0;
                mpi_ctx_->broadcast_int32(
                    &stop_token_count, 1, mpi_coordinated_root_rank_);
                if (stop_token_count < 0)
                {
                    terminateFailedMPIWorkerCommand(
                        "SET_STOP_TOKENS",
                        "received a negative request stop-token count");
                }

                std::vector<int32_t> stop_tokens(
                    static_cast<size_t>(stop_token_count));
                if (stop_token_count > 0)
                {
                    mpi_ctx_->broadcast_int32(
                        stop_tokens.data(),
                        static_cast<size_t>(stop_token_count),
                        mpi_coordinated_root_rank_);
                }
                setStopTokens(stop_tokens);
                break;
            }

            case MPICommand::SET_MTP_REQUEST_POLICY:
            {
                MTPRequestPolicyWire wire{};
                mpi_ctx_->broadcast_int32(
                    wire.data(), wire.size(), mpi_coordinated_root_rank_);
                std::string decode_error;
                const auto policy =
                    decodeMTPRequestPolicy(wire, &decode_error);
                if (!policy)
                {
                    terminateFailedMPIWorkerCommand(
                        "SET_MTP_REQUEST_POLICY",
                        decode_error.empty()
                            ? "received a malformed MTP request policy"
                            : decode_error);
                }
                if (!configureMTPRequestPolicy(*policy))
                {
                    terminateFailedMPIWorkerCommand(
                        "SET_MTP_REQUEST_POLICY",
                        lastError().empty()
                            ? "worker rejected the root-authored MTP request policy"
                            : lastError());
                }
                break;
            }

            case MPICommand::PREFILL:
            {
                /* Receive the typed command header before entering the retained
                 * transaction follower. This is the same continuation-owned
                 * cadence sideband used by decode and forced-token commands. */
                std::array<std::int32_t, 3> command_header{};
                mpi_ctx_->broadcast_int32(
                    command_header.data(),
                    command_header.size(),
                    mpi_coordinated_root_rank_);
                const std::int32_t n_tokens = command_header[0];
                const std::int32_t retired_prefill_tokens = command_header[1];
                const std::int32_t retired_decode_tokens = command_header[2];

                if (n_tokens <= 0 || retired_prefill_tokens < 0 ||
                    retired_decode_tokens < 0)
                {
                    terminateFailedMPIWorkerCommand(
                        "PREFILL",
                        "received an invalid prompt or retired-progress count");
                }

                if (!continuation_request_group_)
                    terminateFailedMPIWorkerCommand(
                        "PREFILL", "worker has no frozen continuation recipient group");
                const auto tokens = continuation_request_group_->receivePrompt(
                    static_cast<std::size_t>(n_tokens), mpi_coordinated_root_rank_);

                /*
                 * This command is the remote half of the same public request
                 * boundary entered by the continuation rank. In particular an
                 * expert-only follower never calls prefill() below, so activate
                 * its process-local histogram authority before it consumes the
                 * first retained transaction ticket. Otherwise certification
                 * quarantine prevents its maintenance worker from receiving
                 * and acknowledging the coordinator's first proposal.
                 */
                if (!activateMoEOverlayDemandAtRequestBoundary())
                {
                    terminateFailedMPIWorkerCommand(
                        "PREFILL",
                        lastError().empty()
                            ? "ExpertOverlay follower rejected request-boundary demand activation"
                            : lastError());
                }

                if ((retired_prefill_tokens != 0 &&
                     (!moe_overlay_device_controller_graph_service_ ||
                      !moe_overlay_device_controller_graph_service_
                           ->notifyInferenceProgress(
                               MoEOverlayDeviceControllerGraphService::
                                   InferencePhase::Prefill,
                               static_cast<std::uint64_t>(
                                   retired_prefill_tokens)))) ||
                    (retired_decode_tokens != 0 &&
                     (!moe_overlay_device_controller_graph_service_ ||
                      !moe_overlay_device_controller_graph_service_
                           ->notifyInferenceProgress(
                               MoEOverlayDeviceControllerGraphService::
                                   InferencePhase::Decode,
                               static_cast<std::uint64_t>(
                                   retired_decode_tokens)))))
                {
                    terminateFailedMPIWorkerCommand(
                        "PREFILL",
                        "worker rejected continuation-authoritative retired inference progress");
                }

                if (moe_overlay_inference_transaction_follower_)
                {
                    /*
                     * A remote ExpertOverlay rank has no token embedding, KV,
                     * logits, or sampler authority during prefill either. The
                     * root graph publishes one authenticated ticket per
                     * retained prefill segment and then a terminal ticket for
                     * this outer command. The world header admits that lifecycle;
                     * the continuation group excludes this follower from prompt
                     * allocation and transport entirely.
                     */
                    const auto follower_result =
                        moe_overlay_inference_transaction_follower_
                            ->runOneCommand();
                    if (!follower_result.ok)
                    {
                        terminateFailedMPIWorkerCommand(
                            "PREFILL",
                            follower_result.error.empty()
                                ? "ExpertOverlay prefill transaction follower failed"
                                : follower_result.error);
                    }
                    if (traceChatGeneratedTokensEnabled())
                    {
                        LOG_INFO("[MPIWorkerLoop] rank " << mpi_ctx_->rank()
                                                         << " completed PREFILL follower command transactions="
                                                         << follower_result.executed_transactions);
                    }
                    PerfStatsCollector::addCounter(
                        "moe_overlay_transaction",
                        "follower_prefill_commands",
                        1.0,
                        "prefill",
                        {},
                        {{"transactions",
                          std::to_string(
                              follower_result.executed_transactions)},
                         {"token_state_mutated", "false"}});
                    notifyHostOverlayMaintenance(
                        "PREFILL transaction-follower maintenance boundary",
                        0u);
                    break;
                }

                if (!prefill(tokens))
                    terminateFailedMPIWorkerCommand("PREFILL", lastError());
                notifyHostOverlayMaintenance(
                    "PREFILL maintenance boundary", 0u);
                break;
            }

            case MPICommand::DECODE_STEP:
            {
                std::array<std::int32_t, 3> command_payload{};
                mpi_ctx_->broadcast_int32(
                    command_payload.data(),
                    command_payload.size(),
                    mpi_coordinated_root_rank_);
                const std::int32_t token_budget = command_payload[0];
                const std::int32_t retired_prefill_tokens =
                    command_payload[1];
                const std::int32_t retired_decode_tokens =
                    command_payload[2];
                if (retired_prefill_tokens < 0 ||
                    retired_decode_tokens < 0 ||
                    (retired_prefill_tokens != 0 &&
                     (!moe_overlay_device_controller_graph_service_ ||
                      !moe_overlay_device_controller_graph_service_
                           ->notifyInferenceProgress(
                               MoEOverlayDeviceControllerGraphService::
                                   InferencePhase::Prefill,
                               static_cast<std::uint64_t>(
                                   retired_prefill_tokens)))) ||
                    (retired_decode_tokens != 0 &&
                     (!moe_overlay_device_controller_graph_service_ ||
                      !moe_overlay_device_controller_graph_service_
                           ->notifyInferenceProgress(
                               MoEOverlayDeviceControllerGraphService::
                                   InferencePhase::Decode,
                               static_cast<std::uint64_t>(
                                   retired_decode_tokens)))))
                {
                    terminateFailedMPIWorkerCommand(
                        "DECODE_STEP",
                        "worker rejected continuation-authoritative retired inference progress");
                }
                if (moe_overlay_inference_transaction_follower_)
                {
                    /*
                     * A heterogeneous expert rank owns neither continuation KV
                     * nor sampling state. It follows the root's authenticated
                     * graph tickets until Complete instead of masquerading as a
                     * second decoder and entering unrelated token collectives.
                     */
                    const auto follower_result =
                        moe_overlay_inference_transaction_follower_
                            ->runOneCommand();
                    if (!follower_result.ok)
                    {
                        terminateFailedMPIWorkerCommand(
                            "DECODE_STEP",
                            follower_result.error.empty()
                                ? "ExpertOverlay transaction follower failed"
                                : follower_result.error);
                    }
                    if (traceChatGeneratedTokensEnabled())
                    {
                        LOG_INFO("[MPIWorkerLoop] rank " << mpi_ctx_->rank()
                                                         << " completed DECODE_STEP follower command transactions="
                                                         << follower_result.executed_transactions);
                    }
                    PerfStatsCollector::addCounter(
                        "moe_overlay_transaction",
                        "follower_decode_commands",
                        1.0,
                        "decode",
                        {},
                        {{"transactions",
                          std::to_string(
                              follower_result.executed_transactions)},
                         {"token_state_mutated", "false"}});
                    notifyHostOverlayMaintenance(
                        "DECODE_STEP transaction-follower maintenance boundary",
                        follower_result.retired_decode_progress_tokens);
                    break;
                }
                setDecodeStepTokenBudget(token_budget);
                GenerationResult decode_result = decodeStep();
                // Rank 0 scopes thinking-budget decode through ChatCompletionHandler;
                // reset workers too so forced-token or later control commands never
                // observe a stale request-local budget.
                setDecodeStepTokenBudget(0);
                if (!decode_result.success())
                    terminateFailedMPIWorkerCommand("DECODE_STEP", decode_result.error);
                notifyHostOverlayMaintenance(
                    "DECODE_STEP maintenance boundary",
                    decode_result.tokens.size());
                break;
            }

            case MPICommand::FORCE_DECODE_TOKEN:
            {
                std::array<std::int32_t, 3> command_payload{};
                mpi_ctx_->broadcast_int32(
                    command_payload.data(),
                    command_payload.size(),
                    mpi_coordinated_root_rank_);
                const std::int32_t forced = command_payload[0];
                const std::int32_t retired_prefill_tokens =
                    command_payload[1];
                const std::int32_t retired_decode_tokens =
                    command_payload[2];
                if (retired_prefill_tokens < 0 ||
                    retired_decode_tokens < 0 ||
                    (retired_prefill_tokens != 0 &&
                     (!moe_overlay_device_controller_graph_service_ ||
                      !moe_overlay_device_controller_graph_service_
                           ->notifyInferenceProgress(
                               MoEOverlayDeviceControllerGraphService::
                                   InferencePhase::Prefill,
                               static_cast<std::uint64_t>(
                                   retired_prefill_tokens)))) ||
                    (retired_decode_tokens != 0 &&
                     (!moe_overlay_device_controller_graph_service_ ||
                      !moe_overlay_device_controller_graph_service_
                           ->notifyInferenceProgress(
                               MoEOverlayDeviceControllerGraphService::
                                   InferencePhase::Decode,
                               static_cast<std::uint64_t>(
                                   retired_decode_tokens)))))
                {
                    terminateFailedMPIWorkerCommand(
                        "FORCE_DECODE_TOKEN",
                        "worker rejected continuation-authoritative retired inference progress");
                }
                if (traceChatGeneratedTokensEnabled())
                {
                    LOG_INFO("[MPIWorkerLoop] rank " << mpi_ctx_->rank()
                                                     << " received forced token "
                                                     << forced);
                }
                if (moe_overlay_inference_transaction_follower_)
                {
                    /*
                     * The forced token is continuation policy state. A remote
                     * expert rank consumes only the authenticated retained
                     * graph (if this command advances model state) followed by
                     * its terminal ticket. It must still join the ordinary MPI
                     * command fence after the follower returns so the next root
                     * command cannot overtake this control boundary.
                     */
                    ScopedMPICoordinatedCommandFence command_fence(
                        mpi_ctx_.get(),
                        /*active=*/true,
                        "forceDecodeTokenFollower");
                    const auto follower_result =
                        moe_overlay_inference_transaction_follower_
                            ->runOneCommand();
                    if (!follower_result.ok)
                    {
                        terminateFailedMPIWorkerCommand(
                            "FORCE_DECODE_TOKEN",
                            follower_result.error.empty()
                                ? "ExpertOverlay forced-token transaction follower failed"
                                : follower_result.error);
                    }
                    if (traceChatGeneratedTokensEnabled())
                    {
                        LOG_INFO("[MPIWorkerLoop] rank " << mpi_ctx_->rank()
                                                         << " completed FORCE_DECODE_TOKEN follower command transactions="
                                                         << follower_result.executed_transactions);
                    }
                    PerfStatsCollector::addCounter(
                        "moe_overlay_transaction",
                        "follower_forced_token_commands",
                        1.0,
                        "decode",
                        {},
                        {{"transactions",
                          std::to_string(
                              follower_result.executed_transactions)},
                         {"token_state_mutated", "false"}});
                    notifyHostOverlayMaintenance(
                        "FORCE_DECODE_TOKEN transaction-follower maintenance boundary",
                        follower_result.retired_decode_progress_tokens);
                    break;
                }
                GenerationResult forced_result = forceDecodeToken(forced);
                if (!forced_result.success())
                    terminateFailedMPIWorkerCommand(
                        "FORCE_DECODE_TOKEN",
                        forced_result.error);
                notifyHostOverlayMaintenance(
                    "FORCE_DECODE_TOKEN maintenance boundary",
                    forced_result.tokens.size());
                break;
            }

            case MPICommand::SKIP_LOGITS_DECODE:
            {
                int32_t skip = 0;
                mpi_ctx_->broadcast_int32(
                    &skip, 1, mpi_coordinated_root_rank_);
                skip_decode_logits_ = skip != 0; // Every rank decides by itself how its output stage finds a greedy token.
                runner_->setSkipLogitsGatherDecode(skip != 0);
                break;
            }

            case MPICommand::SERVING_OPEN:
            {
                int32_t capacity = 0;
                mpi_ctx_->broadcast_int32(&capacity, 1, mpi_coordinated_root_rank_);
                if (std::string error; !openServingRank(capacity, {}, error))
                    LOG_ERROR("[MPIWorkerLoop] rank " << mpi_ctx_->rank() << " cannot serve: " << error);
                break;
            }

            case MPICommand::SERVING_OPERATION:
            {
                int32_t count = 0;
                mpi_ctx_->broadcast_int32(&count, 1, mpi_coordinated_root_rank_);
                std::vector<int32_t> words(static_cast<std::size_t>(std::max(count, 0)));
                mpi_ctx_->broadcast_int32(words.data(), words.size(), mpi_coordinated_root_rank_);
                if (!serving_follower_)
                    terminateFailedMPIWorkerCommand("SERVING_OPERATION", "this rank has no open serving pool");
                try
                {
                    serving_follower_->run(words);
                }
                catch (const std::exception &error)
                {
                    terminateFailedMPIWorkerCommand("SERVING_OPERATION", error.what());
                }
                break;
            }

            case MPICommand::SERVING_CLOSE:
                releasePooledServing();
                break;

            case MPICommand::YIELD_RETAINED_RUNNER:
            {
                if (!mtpRequestPolicyTransitionIsIdle())
                {
                    terminateFailedMPIWorkerCommand(
                        "YIELD_RETAINED_RUNNER",
                        "worker retained live request state after the ordered reset command");
                }
                LOG_DEBUG(
                    "[MPIWorkerLoop] Rank " << mpi_ctx_->rank()
                    << " yielded an idle retained runner");
                mpi_worker_command_lifecycle_ =
                    MPIWorkerCommandLifecycle::YieldedRetainedRunner;
                PerfStatsCollector::addCounter(
                    "orchestration",
                    "retained_runner_session_yields",
                    1.0,
                    "request_teardown",
                    runner_ ? runner_->primaryDeviceId().toString()
                            : std::string{},
                    {{"request_state", "reset"},
                     {"model_state", "retained"}});
                return;
            }

            case MPICommand::SHUTDOWN:
            {
                LOG_DEBUG("[MPIWorkerLoop] Rank " << mpi_ctx_->rank()
                                                  << " received SHUTDOWN");
                /*
                 * The collective receive is the follower's terminal protocol
                 * edge. Publish it locally before draining maintenance so no
                 * later fixture or server cleanup can mutate request state
                 * after this rank has left the command channel.
                 */
                mpi_worker_command_lifecycle_ =
                    MPIWorkerCommandLifecycle::ShutdownPublished;
                shutdownMoEExpertOverlayResidencyMaintenance(
                    MoEOverlayMaintenanceDrainIntent::TerminalContextSeal);
                return;
            }

            default:
                terminateFailedMPIWorkerCommand(
                    "unknown",
                    "received unsupported command tag " + std::to_string(tag));
            }
        }
    }

    PrefixCacheTelemetrySources OrchestrationRunner::prefixCacheTelemetrySources() const
    {
        if (pooled_prefix_telemetry_)
        {
            const auto &disk = (admitted_packed_serving_kv_ ? admitted_packed_serving_kv_ : admitted_gpu_serving_lower_tier_)->disk;
            return {{.participant = runner_ ? runner_->primaryDeviceId().toString() : DeviceId::cpu().toString(),
                .ram_enabled = true, .disk_enabled = disk.has_value(),
                .ram_capacity_bytes = pooled_ram_telemetry_->snapshot().capacity_bytes,
                .disk_capacity_bytes = disk ? disk->quota_bytes : 0,
                .disk_namespace = disk ? disk->directory : std::string{},
                .publisher = pooled_prefix_telemetry_}};
        }
        return runner_ ? runner_->prefixCacheTelemetrySources() : PrefixCacheTelemetrySources{};
    }

    // =========================================================================
    // Continuous-batching serving session
    // =========================================================================

    int OrchestrationRunner::servingBatchCapacity() const
    {
        if (!initialization_lifecycle_.readyForInference() || !runner_)
            return 0;
        if (admitted_gpu_serving_) return static_cast<int>(admitted_gpu_serving_->seats);
        // Without serving rows the graphs still serve one request at a time.
        return servingBatchUnsupportedReason().empty() ? runner_->batch_size() : 1;
    }

    std::string OrchestrationRunner::oneAtATimeServingRefusal() const
    {
        if (const auto refusal = oneAtATimeGPUServingRefusal(
                architecture(), primaryDeviceId().is_gpu(), primaryDeviceId().is_cuda(), no_paged_pool_reason_);
            !refusal.empty())
            return refusal;
        return oneAtATimeGPUDrafterRefusal(plan_.speculation &&
                                           (plan_.speculation->method() == DrafterMethod::DSparkBlock ||
                                            plan_.speculation->method() == DrafterMethod::LearnedNextN) &&
                                           primaryDeviceId().is_gpu(), no_paged_pool_reason_);
    }

    std::string OrchestrationRunner::servingBatchUnsupportedReason() const
    {
        if (!initialization_lifecycle_.readyForInference() || !runner_)
            return "the runner is not ready for inference";
        if (servesOverRanks() && !admitted_packed_serving_kv_)
            return no_paged_pool_reason_.empty() ? "continuous batching over these ranks is not implemented yet" : no_paged_pool_reason_;
        return no_paged_pool_reason_.empty() ? runner_->servingRowsUnsupportedReason() : no_paged_pool_reason_;
    }

    namespace
    {
        /**
         * @brief The session's MTP rounds, behind the same pool gate as every pooled forward.
         *
         * The step plan made room for the verifier rows. If their frames are
         * missing after all, the round is refused before anything is submitted,
         * which fails only that request. Proposals
         * and settlement go straight to the runner. The shifted page class needs
         * no step plan of its own: room in the main pool is room for both
         * (pooledShiftedSpareFrames).
         */
        class PooledServingMTPRounds final : public IServingMTPExecutor
        {
        public:
            PooledServingMTPRounds(IServingMTPExecutor &runner, PooledServingSlotOwner &pooled)
                : runner_(runner), pooled_(pooled) {}
            bool bindServingMTP(PooledServingSlotOwner *seats, CPUServingMTPState *state) override
            {
                return runner_.bindServingMTP(seats, state);
            }
            int maxServingDraftDepth() const override { return runner_.maxServingDraftDepth(); }
            bool proposeServingDrafts(std::span<const ServingDraftRequest> requests) override
            {
                return runner_.proposeServingDrafts(requests);
            }
            bool sharesVerifierAcrossDraftCounts() const override { return runner_.sharesVerifierAcrossDraftCounts(); }
            bool forwardServingVerifier(std::span<const ServingVerifierRequest> requests) override
            {
                refused_before_submission_ = false;
                error_.clear();
                std::vector<int> slots;
                std::vector<std::vector<int>> tokens;
                for (const auto &request : requests)
                {
                    slots.push_back(request.slot);
                    tokens.emplace_back(request.rows.begin(), request.rows.end());
                }
                if (!pooled_.hasRoom(slots, tokens, error_))
                {
                    refused_before_submission_ = true;
                    return false;
                }
                return runner_.forwardServingVerifier(requests);
            }
            const float *servingVerifierLogits(int request, int row) const override
            {
                return runner_.servingVerifierLogits(request, row);
            }
            bool settleServingVerifier(std::span<const int> accepted_rows) override
            {
                return runner_.settleServingVerifier(accepted_rows);
            }
            bool servingVerifierRefusedBeforeSubmission() const override { return refused_before_submission_; }
            /** @return Why the pool refused the latest verifier, or empty. */
            const std::string &error() const noexcept { return error_; }
        private:
            IServingMTPExecutor &runner_;
            PooledServingSlotOwner &pooled_;
            std::string error_;
            bool refused_before_submission_ = false;
        };

        /** @brief How the ranks of a session reach each other: worker commands and one gather. */
        class MPIServingRankLink final : public IServingRankLink
        {
        public:
            /**
             * @param announce Tells the other ranks that an operation follows.
             * @param abandon Ends all ranks; does not return.
             */
            MPIServingRankLink(const IMPIContext &ranks, int leader, std::function<void()> announce,
                               std::function<void(const std::string &)> abandon)
                : ranks_(ranks), leader_(leader), announce_(std::move(announce)), abandon_(std::move(abandon)) {}
            void publish(std::span<const std::int32_t> operation) override
            {
                announce_();
                auto count = static_cast<std::int32_t>(operation.size());
                ranks_.broadcast_int32(&count, 1, leader_);
                words_.assign(operation.begin(), operation.end());
                ranks_.broadcast_int32(words_.data(), words_.size(), leader_);
            }
            bool agree(std::uint64_t value) override
            {
                std::vector<std::uint64_t> all(static_cast<std::size_t>(ranks_.world_size()));
                ranks_.allgather_bytes(&value, all.data(), sizeof(value));
                return std::all_of(all.begin(), all.end(), [&](auto other) { return other == value; });
            }
            void share(std::span<std::int32_t> words) override { ranks_.broadcast_int32(words.data(), words.size(), leader_); }
            void worst(std::span<std::uint8_t> codes) override
            {
                std::vector<std::uint8_t> all(codes.size() * static_cast<std::size_t>(ranks_.world_size()));
                ranks_.allgather_bytes(codes.data(), all.data(), codes.size());
                for (std::size_t i = 0; i < all.size(); ++i)
                    codes[i % codes.size()] = std::max(codes[i % codes.size()], all[i]);
            }
            std::vector<std::uint64_t> common(std::span<const std::uint64_t> values) override
            {
                const auto ranks = static_cast<std::size_t>(ranks_.world_size());
                const int own = static_cast<int>(values.size_bytes());
                std::vector<int> sizes(ranks), starts(ranks);
                ranks_.allgather_bytes(&own, sizes.data(), sizeof(own));
                std::exclusive_scan(sizes.begin(), sizes.end(), starts.begin(), 0);
                std::vector<std::uint64_t> all(static_cast<std::size_t>(starts.back() + sizes.back()) / sizeof(std::uint64_t));
                ranks_.allgatherv_bytes(values.data(), own, all.data(), sizes.data(), starts.data());
                std::vector<std::set<std::uint64_t>> known;
                for (std::size_t rank = 0; rank < ranks; ++rank)
                {
                    const auto *first = all.data() + static_cast<std::size_t>(starts[rank]) / sizeof(std::uint64_t);
                    known.emplace_back(first, first + static_cast<std::size_t>(sizes[rank]) / sizeof(std::uint64_t));
                }
                all.resize(static_cast<std::size_t>(sizes.front()) / sizeof(std::uint64_t));
                std::erase_if(all, [&](auto value) {
                    return std::any_of(known.begin(), known.end(), [&](const auto &rank) { return !rank.contains(value); });
                });
                return all;
            }
            [[noreturn]] void abandon(const std::string &reason) override
            {
                abandon_(reason);
                std::abort();
            }

        private:
            const IMPIContext &ranks_;
            const int leader_;
            std::function<void()> announce_;
            std::function<void(const std::string &)> abandon_;
            std::vector<std::int32_t> words_;
        };

        /** @brief The session's row-execution seam over the inference runner. */
        class InferenceRunnerServingRows final : public IServingRowExecutor
        {
        public:
            /**
             * @param mtp Resolved depth policy of MTP rounds; used only
             *        when the runner serves with MTP.
             */
            InferenceRunnerServingRows(IInferenceRunner &runner,
                                       PooledServingSlotOwner &pooled,
                                       std::optional<ServingMTPBinding> mtp)
                : runner_(runner), pooled_(pooled)
            {
                if (auto *rounds = runner_.servingMTPExecutor(); rounds && mtp)
                {
                    mtp_rounds_.emplace(*rounds, pooled_);
                    mtp_binding_ = *mtp;
                    mtp_binding_->executor = &*mtp_rounds_;
                }
            }
            const ServingMTPBinding *servingMTP() const override
            {
                return mtp_binding_ ? &*mtp_binding_ : nullptr;
            }
            bool forwardServingRows(const std::vector<int> &slots,
                                    const std::vector<std::vector<int>> &rows) override
            {
                if (rows.empty() || rows.size() != slots.size()) return false;
                // The step plan made room for these rows. The forward
                // must not find out in the middle that it did not.
                pooled_error_.clear();
                refused_before_submission_ = false;
                if (!pooled_.hasRoom(slots, rows, pooled_error_))
                {
                    refused_before_submission_ = true;
                    return false;
                }
                struct DetachSeats
                {
                    IInferenceRunner &runner;
                    ~DetachSeats()
                    {
                        runner.setPooledServingGroup({});
                        runner.setPooledServingBinding(nullptr);
                    }
                } detach{runner_};
                // A step decodes one token for each request of a group, or
                // computes one prompt chunk of a single request.
                std::vector<PooledKVBlockForward *> seats;
                seats.reserve(slots.size());
                for (const int slot : slots)
                {
                    seats.push_back(pooled_.bindingFor(slot));
                    if (!seats.back()) return false;
                }
                if (rows.size() == 1 && rows.front().size() > 1)
                    runner_.setPooledServingBinding(seats.front());
                else
                    runner_.setPooledServingGroup(seats);
                if (!runner_.forwardServingRows(slots, rows)) return false;
                // The seat now holds exactly its committed rows. Save a planned
                // recurrent boundary before any later row can advance it.
                for (const int slot : slots) pooled_.captureBoundary(slot);
                return true;
            }
            bool stagePromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) override
            {
                return runner_.stagePromptEmbeddingRows(std::move(rows));
            }
            IPooledServingSeats &seats() const override { return pooled_; }
            bool servingStepRefusedBeforeSubmission() const override
            {
                return refused_before_submission_;
            }
            const float *servingRowLogits(int row) const override
            {
                return runner_.servingRowLogits(row);
            }
            bool resetServingRow(int slot) override
            {
                pooled_.releaseSlot(slot);
                return runner_.resetServingRow(slot);
            }
            std::string servingRowError() const override
            {
                if (!pooled_error_.empty()) return pooled_error_;
                if (mtp_rounds_ && !mtp_rounds_->error().empty()) return mtp_rounds_->error();
                return runner_.servingRowError();
            }

        private:
            IInferenceRunner &runner_;
            PooledServingSlotOwner &pooled_;
            std::string pooled_error_;
            bool refused_before_submission_ = false;
            std::optional<PooledServingMTPRounds> mtp_rounds_;
            std::optional<ServingMTPBinding> mtp_binding_;
        };
    } // namespace

    ServingGeometry OrchestrationRunner::servingGeometry() const
    {
        return ServingGeometry{
            .page_tokens = plan_.runtime.prefix_cache.block_size,
            .chunk_tokens = config_.prefill_max_bucket_size.value_or(kDefaultPrefillGraphMaxBucketSize)};
    }

    bool OrchestrationRunner::setupPooledServing(int capacity, std::function<void()> wakeup, std::string &error)
    {
        // Everything up to the disk tier can fail on one rank alone. The others then stop here too.
        struct Together
        {
            const IMPIContext *ranks;
            bool all()
            {
                const auto *asked = std::exchange(ranks, nullptr);
                return !asked || agreeWithAllRanks(*asked, true);
            }
            ~Together() { if (ranks) (void)agreeWithAllRanks(*ranks, false); }
        } together{servesOverRanks() ? mpi_ctx_.get() : nullptr};
        const auto &packed = admitted_packed_serving_kv_;
        if (!packed || !runner_ || !packed->forward_workspaces || !physical_memory_authority_)
        {
            error = "packed CPU serving is missing its startup-admitted KV owner";
            return false;
        }
        const auto geometry = servingGeometry();
        const int context = plan_.runtime.max_seq_len > 0 ? plan_.runtime.max_seq_len : config_.max_seq_len;
        const auto &workspace = *packed->forward_workspaces;
        // The runner has checked the content of the pages against its graph.
        if (capacity <= 0 || static_cast<std::size_t>(capacity) > workspace.seats ||
            workspace.max_rows != std::min(context, geometry.chunk_tokens))
        {
            error = "packed CPU serving geometry differs from the startup-admitted KV owner";
            return false;
        }
        try
        {
            auto instance = PagedKVInstance::create(physical_memory_authority_, *packed,
                runner_->primaryDeviceId(), CPUStoragePlacement::local(), &error);
            if (!instance) return false;
            auto admitted = std::make_unique<PagedKVInstance>(std::move(*instance));
            // Pooled MTP: the shifted history is its own instance (page role
            // Shifted) from the same authority, and each seat's pending main
            // hidden rows are a request-owned bank on the priced rollback line.
            std::unique_ptr<PagedKVInstance> shifted;
            std::unique_ptr<CPUServingMTPState> mtp_state;
            if (const auto &shifted_plan = admitted_packed_serving_shifted_kv_)
            {
                auto *mtp = runner_->servingMTPExecutor();
                if (!mtp || shifted_plan->table_geometry.role != PagedKVPageRole::Shifted)
                {
                    error = "packed CPU MTP serving has no runner MTP executor or shifted page class";
                    return false;
                }
                auto instance = PagedKVInstance::create(physical_memory_authority_, *shifted_plan,
                    runner_->primaryDeviceId(), CPUStoragePlacement::local(), &error);
                if (!instance) return false;
                shifted = std::make_unique<PagedKVInstance>(std::move(*instance));
                // Every admitted seat, as priced: a session may open fewer, but it resets all of them.
                mtp_state = std::make_unique<CPUServingMTPState>(shifted_plan->mtp_state.value(),
                    runner_->primaryDeviceId(), *physical_memory_authority_);
            }
            // Cached prompts are bounded by the planned page-table roots, not
            // by the number of requests.
            auto slots = std::make_unique<PooledServingSlotOwner>(*admitted, capacity,
                static_cast<std::size_t>(capacity) + packed->idle_prefixes,
                plan_.runtime.prefix_cache.enabled ? PooledPrefixReuse::Enabled
                                                   : PooledPrefixReuse::Disabled,
                shifted.get(),
                servesOverRanks() ? PooledPrefixCache::Clock([this] { return serving_seconds_; })
                                  : PooledPrefixCache::Clock(PooledPrefixCache::wallSeconds));
            if (mtp_state) slots->bindMTP(*mtp_state);
            const auto &prefix = plan_.runtime.prefix_cache;
            if (prefix.enabled && prefix.terminal_state == PrefixCacheTerminalStateMode::On)
                slots->cache().bindTerminalRows(vocabSize(), mtp_state ? mtp_state->geometry().residual_width : 0,
                    packed->terminal_rows,
                    runner_->primaryDeviceId(), physical_memory_authority_);
            auto *seat_state = runner_->servingSeatState();
            std::unique_ptr<JoinedServingSeatState> joined;
            if (mtp_state && mtp_state->geometry().zeroStart())
            {
                if (!seat_state) throw std::logic_error("a waiting hidden row is saved with a seat's other state only");
                joined = std::make_unique<JoinedServingSeatState>(*seat_state, std::vector{mtp_state->waitingRow()});
                seat_state = joined.get();
            }
            if (seat_state && prefix.enabled)
                slots->bindRecurrent(*seat_state, packed->recurrent_checkpoint_images,
                    runner_->primaryDeviceId(), physical_memory_authority_);
            if (!together.all())
            {
                error = "another rank could not open its KV pool (see its error)";
                return false;
            }
            if (prefix.enabled)
            {
                slots->cache().bindTelemetry(pooled_ram_telemetry_, pooled_disk_telemetry_);
                if (packed->disk)
                    slots->cache().bindDisk(*packed->disk, prefixProducerIdentity(), std::move(wakeup),
                        std::chrono::seconds(1), serving_link_.get());
            }
            if (mtp_state && !runner_->servingMTPExecutor()->bindServingMTP(slots.get(), mtp_state.get()))
            {
                error = runner_->servingRowError();
                return false;
            }
            std::vector<PooledKVBlockForward *> seats;
            for (std::size_t seat = 0; seat < admitted->forwardSeatCount(); ++seat) seats.push_back(&admitted->forwardSeat(seat));
            if (!runner_->declareServingWorkspace(seats, shifted ? &shifted->forwardSeat(0) : nullptr))
            {
                error = "the graphs of the serving session could not be declared (see the preceding error)";
                return false;
            }
            pooled_instance_ = std::move(admitted);
            pooled_shifted_instance_ = std::move(shifted);
            pooled_mtp_state_ = std::move(mtp_state);
            pooled_seat_state_ = std::move(joined);
            pooled_slots_ = std::move(slots);
            return true;
        }
        catch (const std::exception &refusal)
        {
            error = std::string("pooled serving memory admission failed: ") + refusal.what();
            return false;
        }
    }

    std::optional<ServingMTPBinding> OrchestrationRunner::servingMTPBinding() const
    {
        if (!pooled_mtp_state_) return std::nullopt;
        // Pooled MTP rounds use the request depth policy of the admitted
        // continuation (backend and model class bound as for scalar MTP).
        return ServingMTPBinding{
            .executor = nullptr,
            .depth_policy = resolveMTPDepthPolicyConfig(resolveMTPRequestDepthPolicyContext(
                plan_.runtime.mtp, runner_->primaryDeviceId(), model_ctx_.get())),
            .configured_draft_tokens = plan_.runtime.mtp.draft_tokens,
        };
    }

    bool OrchestrationRunner::openServingRank(int capacity, std::function<void()> wakeup, std::string &error)
    {
        runner_->clear_cache();
        serving_link_ = std::make_unique<MPIServingRankLink>(*mpi_ctx_, mpi_coordinated_root_rank_,
            [this] { broadcastCommand(MPICommand::SERVING_OPERATION); },
            [this](const std::string &reason) { terminateFailedMPIWorkerCommand("SERVING_OPERATION", reason); });
        bool open = setupPooledServing(capacity, std::move(wakeup), error);
        if (!agreeWithAllRanks(*mpi_ctx_, open))
        {
            if (open) error = "another rank could not open its KV pool (see its error)";
            open = false;
        }
        if (!open)
        {
            releasePooledServing();
            return false;
        }
        serving_rows_adapter_ = std::make_unique<InferenceRunnerServingRows>(*runner_, *pooled_slots_, servingMTPBinding());
        const ServingRankState own{.rows = serving_rows_adapter_.get(), .seats = pooled_slots_.get(),
            .pool = pooled_slots_.get(), .seconds = &serving_seconds_, .vocab = vocabSize()};
        if (mpi_ctx_->rank() == mpi_coordinated_root_rank_)
            serving_leader_ = std::make_unique<ServingRankLeader>(own, *serving_link_, PooledPrefixCache::wallSeconds);
        else
            serving_follower_ = std::make_unique<ServingRankFollower>(own, *serving_link_);
        return true;
    }

    bool OrchestrationRunner::beginServingBatch(
        int capacity, std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage,
        std::function<void()> wakeup)
    {
        if (serving_session_)
            return setError("Serving batch session is already open");
        if (batched_decode_active_)
            return setError("Serving batch cannot open over a fixed request batch");
        const int supported = servingBatchCapacity();
        if (supported <= 0)
            return setError(servingBatchUnsupportedReason());
        if (capacity <= 0 || capacity > supported)
            return setError("Serving batch capacity " + std::to_string(capacity) +
                            " outside the runner's admitted " + std::to_string(supported) + " slots");
        const int context = plan_.runtime.max_seq_len > 0 ? plan_.runtime.max_seq_len : config_.max_seq_len;
        if (!servingBatchUnsupportedReason().empty())
        {
            if (const auto refusal = oneAtATimeServingRefusal(); !refusal.empty())
                return setError(refusal);
            clearCache();
            serving_session_ = std::make_unique<SingleRequestSession>(*this, context, kServingWaitingRequests);
            return true;
        }
        if (auto *window = runner_->gpuServingWindow())
        {
            std::string error;
            if (!openGPULowerTier(window->arithmeticIdentity(), std::move(wakeup), error)) return setError(error);
            MTPRuntimeConfig session_mtp = plan_.runtime.mtp;
            if (plan_.speculation && !session_mtp.enabled &&
                plan_.speculation->depthPolicy() == deepseek4::SpeculativeDepthPolicy::ConfidenceCost)
            {
                session_mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
                session_mtp.depth_policy.min_depth = 1;
                session_mtp.depth_policy.max_depth = plan_.speculation->comparisons();
            }
            serving_session_ = std::make_unique<GPUServingSession>(*window, kServingWaitingRequests, admitted_gpu_serving_->most_steps, gpu_lower_tier_.get(), session_mtp);
            return true;
        }
        std::string error;
        if (servesOverRanks())
        {
            if (!mpi_coordinated_mode_ || mpi_ctx_->rank() != mpi_coordinated_root_rank_)
                return setError("Serving over several ranks starts on the rank that the others follow");
            broadcastCommand(MPICommand::SERVING_OPEN);
            int32_t seats = capacity;
            mpi_ctx_->broadcast_int32(&seats, 1, mpi_coordinated_root_rank_);
            if (!openServingRank(capacity, std::move(wakeup), error))
                return setError(error);
            return openServingSession(*serving_leader_, capacity, std::move(decision_storage));
        }
        // Every slot starts empty; the scalar request path is retired for the
        // session's lifetime because the slots own all live sequence state.
        runner_->clear_cache();
        // The physical owner comes first. The session borrows one adapter
        // that retains the exact owner pointer for the whole serving lifetime.
        if (!setupPooledServing(capacity, std::move(wakeup), error))
            return setError(error);
        serving_rows_adapter_ = std::make_unique<InferenceRunnerServingRows>(
            *runner_, *pooled_slots_, servingMTPBinding());
        return openServingSession(*serving_rows_adapter_, capacity, std::move(decision_storage));
    }

    bool OrchestrationRunner::servesFirstTokenAlone() const
    {
        // For a model that always holds one request. It has no drafts, which a window of one token would leave unverified, and no moving experts,
        // whose maintenance follows the windows. A CPU returns every token by itself anyway.
        const auto caps = modelCapabilitiesOf(architecture());
        return serving_session_ && primaryDeviceId().is_gpu() && !caps.several_requests && !caps.learned_mtp && !caps.moving_routed_experts;
    }

    bool OrchestrationRunner::openServingSession(IServingRowExecutor &rows, int capacity,
        std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage)
    {
        const int context = plan_.runtime.max_seq_len > 0 ? plan_.runtime.max_seq_len : config_.max_seq_len;
        auto session = std::make_unique<ServingSession>(rows, context,
            vocabSize(), servingGeometry().chunk_tokens);
        session->setTraceRecorder(serving_trace_recorder_);
        // The session queues as many requests as the HTTP layer admits to
        // wait: the fixed waiting depth of every --parallel N server (its
        // response buffers are N + that depth). A smaller session queue
        // would refuse requests the HTTP layer has already accepted.
        const int queue_depth = kServingWaitingRequests;
        std::string error;
        if (!session->begin(capacity, servingBatchCapacity(), error, std::move(decision_storage), queue_depth))
        {
            releasePooledServing();
            return setError(error);
        }
        serving_session_ = std::move(session);
        return true;
    }

    bool OrchestrationRunner::submitServingRequest(ServingBatchRequest request)
    {
        if (!serving_session_)
            return setError("Serving batch session is not open");
        std::string error;
        const auto outcome = serving_session_->submit(std::move(request), error);
        if (outcome == ServingSubmissionOutcome::Refused)
            return setError(error);
        return true; // Direct and Queued both accept the request.
    }

    void OrchestrationRunner::cancelServingRequest(std::uint64_t id)
    {
        if (serving_session_)
            serving_session_->cancel(id);
    }

    void OrchestrationRunner::grantServingTokens(std::uint64_t id, int tokens)
    {
        if (serving_session_)
            serving_session_->grant(id, tokens);
    }

    void OrchestrationRunner::forceServingToken(std::uint64_t id, int32_t token)
    {
        if (serving_session_)
            serving_session_->force(id, token);
    }

    bool OrchestrationRunner::servingBatchIdle() const
    {
        return !serving_session_ || serving_session_->idle();
    }

    bool OrchestrationRunner::servingBatchHasRunnableWork() const
    {
        return serving_session_ && serving_session_->hasRunnableWork();
    }

    void OrchestrationRunner::endServingBatch()
    {
        const bool healthy = serving_session_ && serving_session_->failure().empty();
        if (serving_session_)
            serving_session_->end();
        serving_session_.reset();
        if (healthy && serving_leader_)
            serving_leader_->persist();
        else if (healthy && pooled_slots_)
            pooled_slots_->cache().persist();
        else if (healthy && gpu_lower_tier_)
            gpu_lower_tier_->cache().persist();
        releasePooledServing();
    }

    void OrchestrationRunner::releasePooledServing() noexcept
    {
        if (serving_leader_) broadcastCommand(MPICommand::SERVING_CLOSE);
        serving_leader_.reset();
        serving_follower_.reset();
        serving_link_.reset();
        serving_rows_adapter_.reset();
        // The runner borrows the seat owner and the MTP state; detach it
        // before either retires. Seats retire before the instances they use.
        if (runner_ && pooled_mtp_state_)
            if (auto *mtp = runner_->servingMTPExecutor())
                (void)mtp->bindServingMTP(nullptr, nullptr);
        pooled_slots_.reset();
        pooled_seat_state_.reset();
        pooled_mtp_state_.reset();
        pooled_shifted_instance_.reset();
        pooled_instance_.reset();
        gpu_lower_tier_.reset();
        gpu_lower_instance_.reset();
    }

    std::string OrchestrationRunner::pagedStoreDirectory(const std::string &parent, ActivationPrecision codec, int layers, int page_tokens, bool mtp, int first_layer, std::string &error)
    {
        std::vector<std::filesystem::path> artifacts;
        for (const auto &path : model_ctx_->artifactPaths()) artifacts.emplace_back(path);
        const auto identity = sha256FileSetIdentityHex(artifacts, &error);
        if (!identity)
        {
            error = "The disk tier of the KV pool cannot identify the loaded model artifact: " + error;
            return {};
        }
        error.clear();
        const auto &profile = planningModelMetadata().memoryProfile();
        return (std::filesystem::path(parent) / packedCPUServingDiskSubdirectory(*identity, codec, layers, profile.n_kv_heads, profile.head_dim, page_tokens, mtp,
            plan_.rank, mpi_ctx_ ? mpi_ctx_->world_size() : 1, first_layer)).string();
    }

    bool OrchestrationRunner::resolveGPULowerTier(const PrefixCacheRuntimeConfig &prefix, int layers, int page_tokens, bool mtp, int cards, std::optional<PagedKVTierLimits> &tier, std::string &error)
    {
        if (error = gpuServingLowerTierLimits(prefix, config_.benchmark_mode, tier); !error.empty()) return false;
        if (!tier) return true;
        auto &below = *tier;
        if (below.diskEnabled())
        {
            below.disk_dir = pagedStoreDirectory(below.disk_dir, resolveKVCacheStoragePrecision(plan_.runtime.kv_cache_precision, false), layers, page_tokens, mtp, 0, error);
            if (!error.empty()) { tier.reset(); return false; }
            // Rows of a GPU have other bytes than those of a CPU, and a page of several cards has the rows of all of them.
            below.disk_dir += cards > 1 ? ".cuda" + std::to_string(cards) : ".cuda";
        }
        return true;
    }

    void OrchestrationRunner::publishGPUServing(const MemoryPlan &plan)
    {
        admitted_gpu_serving_ = plan.gpuServing();
        admitted_gpu_serving_lower_tier_ = plan.gpuServingLowerTier();
        if (const auto &packed = admitted_packed_serving_kv_ ? admitted_packed_serving_kv_ : admitted_gpu_serving_lower_tier_; packed && plan_.runtime.prefix_cache.enabled)
        {
            // Retained prefixes share the pool with running requests, so the
            // whole pool is the capacity they can reach.
            const auto &pool = packed->pool_geometry;
            pooled_ram_telemetry_ = std::make_shared<PrefixCacheTierTelemetry>(
                pool.frames * pool.page.bytes() + packed->retained_state_bytes);
            pooled_disk_telemetry_ = packed->disk
                ? std::make_shared<PrefixCacheTierTelemetry>(packed->disk->quota_bytes) : nullptr;
            pooled_prefix_telemetry_ = std::make_shared<PrefixCacheTelemetry>();
            pooled_prefix_telemetry_->bind(pooled_ram_telemetry_, pooled_disk_telemetry_);
        }
    }

    void OrchestrationRunner::requestGPUServingGroup(DevicePlanConfig &card, int cards, std::optional<std::size_t> most_bytes, const std::optional<PagedKVTierLimits> &lower_tier)
    {
        const int drafts = (plan_.speculation &&
                            (plan_.speculation->method() == DrafterMethod::DSparkBlock ||
                             plan_.speculation->method() == DrafterMethod::LearnedNextN))
            ? gpuServingDrafts(plan_.speculation->comparisons()) : 0;
        const std::string refusal = declareGPUServingGroup(card, {.profile = planningModelMetadata().memoryProfile(),
            .seats = plan_.runtime.gpu_serving_group_seats, .block_size = plan_.runtime.prefix_cache.block_size,
            .most_chunk_rows = config_.prefill_max_bucket_size, .drafts = drafts, .lower_tier = lower_tier,
            .records_logits = records_serving_logits_, .most_bytes = most_bytes}, cards);
        if (!refusal.empty()) no_paged_pool_reason_ = refusal;
    }

    bool OrchestrationRunner::openGPULowerTier(std::uint64_t arithmetic, std::function<void()> wakeup, std::string &error)
    {
        if (!admitted_gpu_serving_lower_tier_) return true;
        const auto &plan = *admitted_gpu_serving_lower_tier_;
        try
        {
            auto instance = PagedKVInstance::create(physical_memory_authority_, plan, DeviceId::cpu(), CPUStoragePlacement::local(), &error);
            if (!instance) return false;
            gpu_lower_instance_ = std::make_unique<PagedKVInstance>(std::move(*instance));
            const auto &session = *admitted_gpu_serving_;
            gpu_lower_tier_ = std::make_unique<GPUServingPooledTier>(*gpu_lower_instance_, session.joinedPages(), session.page_rows, static_cast<int>(session.seats), session.seats + plan.idle_prefixes);
            if (plan.terminal_rows) gpu_lower_tier_->cache().bindTerminalRows(vocabSize(), 0, plan.terminal_rows, DeviceId::cpu(), physical_memory_authority_);
            if (session.state_bytes)
                gpu_lower_tier_->bindRecurrent(session.cards * session.state_bytes, {session.state_bytes, session.state_spans, session.cards}, plan.recurrent_checkpoint_images, physical_memory_authority_);
            gpu_lower_tier_->cache().bindTelemetry(pooled_ram_telemetry_, pooled_disk_telemetry_);
            if (plan.disk) gpu_lower_tier_->cache().bindDisk(*plan.disk, prefixProducerIdentity(arithmetic), std::move(wakeup));
            return true;
        }
        catch (const std::exception &refusal)
        {
            gpu_lower_tier_.reset();
            gpu_lower_instance_.reset();
            error = std::string("RAM and disk below the GPU could not be opened: ") + refusal.what();
            return false;
        }
    }

    void OrchestrationRunner::setServingTraceRecorder(std::shared_ptr<IServingTraceRecorder> recorder)
    {
        serving_trace_recorder_ = std::move(recorder);
        if (serving_session_)
            serving_session_->setTraceRecorder(serving_trace_recorder_);
    }

    int sampleServingDecision(Sampler &sampler, const float *logits, std::size_t vocab_size,
                              const SamplingParams &params, int logical_position)
    {
        return sampleHostLogitsAtLogicalPosition(sampler, logits, vocab_size, params, logical_position);
    }

    std::vector<ServingBatchEvent> OrchestrationRunner::stepServingBatch()
    {
        if (!serving_session_) return {};
        auto events = serving_session_->step();
        if (!pooled_slots_) return events; // A session on this runner's scalar calls ran the maintenance itself.
        std::uint64_t committed = 0;
        for (const auto &event : events) committed += event.tokens.size();
        if (committed && !maybeApplyMoERebalance(committed))
            throw std::runtime_error("maintenance after a decode step failed: " + last_error_);
        return events;
    }

} // namespace llaminar2
