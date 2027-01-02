/** @file LMHeadStage.cpp
 * @brief Original LM-head execution, row materialization and serial arithmetic ownership.
 * Identity layouts borrow their explicit device counts. Compact all-position
 * inputs are already fully written and bind fixed rows, independent of enclosing
 * verifier prefixes. Original operation scopes retain input/prepared/output
 * identity before backend subgrouping; no live count is read on the host.
 */

#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#include "LMHeadStage.h"
#include "CPULMHeadShadowScreen.h"
#include "StageWeightBytesEstimate.h"
#include "collective/ITPContext.h"
#include "kernels/cpu/CPURetainedTeamBarrier.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#ifdef HAVE_ROCM
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#endif
#ifdef HAVE_CUDA
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmKernel.h"
#endif
#include "../../../backends/BackendManager.h"
#include "../../../backends/IBackend.h"
#include "../../local_execution/graph/GraphCaptureGuard.h"
#include "../../../utils/DebugEnv.h"
#include "../../../tensors/Tensors.h"
#include "../../../transfer/TransferEngine.h"
#include "../../../utils/Logger.h"
#include "../../../utils/GemmContext.h"
#include "../../../utils/OpenMPUtils.h"
#include "../../../utils/PerfStatsCollector.h"
#include "../../../loaders/PreparedWeightStore.h"
#include "kernels/common/VerifierProjectionBundle.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace llaminar2
{

    // =============================================================================
    // LMHeadStage Implementation
    // =============================================================================

    struct LMHeadStage::RetainedCPUSingleRowState
    {
        cpu::native_quantised::CPUNativeQuantisedGemmKernel *kernel = nullptr;
        cpu::native_quantised::CPUNativeQuantisedGemmKernel::RetainedSingleRowBinding binding{};
        const TensorBase *hidden_base = nullptr;
        TensorBase *logits_base = nullptr;
        TensorBase *gathered_base = nullptr;
        TensorBase *verifier_pairs_base = nullptr;
        const std::int32_t *draft_shortlist_ptr = nullptr;
        int draft_shortlist_max_extra = 0;
        cpu::lm_head_shadow::CPULMHeadShadowCompactResult *compact_result_ptr = nullptr;
        std::shared_ptr<const cpu::lm_head_shadow::CPULMHeadShadowSlab> prewarmed_shadow_slab;
        cpu::lm_head_shadow::CPULMHeadShadowEngine shadow_engine;
        cpu::lm_head_shadow::CPUVerifierCompactArgmaxScratch verifier_argmax_scratch;
        std::array<float, 2> native_compact_pair{};
        bool shadow_ready = false;
        bool native_compact_argmax_ready = false;
        bool verifier_shadow_ready = false;
        bool multi_row_verifier = false;
        bool ready = false;
    };

    LMHeadStage::LMHeadStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        const bool want_cpu_shadow =
            !params_.device_id.is_gpu() &&
            ((params_.cpu_shadow_screen.has_value() &&
              cpu::lm_head_shadow::isShadowModeUsingQ4Slab(params_.cpu_shadow_screen->mode)) ||
             (params_.cpu_verifier_compact_argmax.has_value() &&
              params_.cpu_verifier_compact_argmax->use_exact_certified_shadow));
        if (want_cpu_shadow &&
            !llaminar::v2::inLexicalWorkshare() &&
            params_.prepared_store &&
            params_.prepared_ref.has_value() &&
            params_.prepared_store->contains(*params_.prepared_ref))
        {
            if (auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(
                    params_.prepared_store->gemmKernel(*params_.prepared_ref)))
            {
                const auto &packed = native_kernel->packedWeights();
                if (packed.hasInterleavedData() && packed.N > 0 && packed.K > 0 && (packed.K & 31) == 0)
                {
                    if (auto slab = cpu::lm_head_shadow::getOrBuildCPULMHeadShadowSlab(packed))
                    {
                        native_kernel->retainLMHeadShadowSlab(slab);
                        retained_cpu_state_ = std::make_unique<RetainedCPUSingleRowState>();
                        retained_cpu_state_->prewarmed_shadow_slab = std::move(slab);
                    }
                }
            }
        }
    }

    struct LMHeadStage::FusedCompletionState
    {
        DeviceWorkspaceManager *workspace = nullptr;
        uint64_t generation = 0;
        uint32_t *counter_device = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> lease;
        uint32_t *shadow_control_device = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> shadow_control_lease;
        int32_t *draft_shortlist_device = nullptr;
        std::shared_ptr<const WorkspaceBufferLease> draft_shortlist_lease;
        LMHeadShadowDeviceView shadow_view{};
        bool shadow_ready = false;
    };

    LMHeadStage::~LMHeadStage() = default;

    bool LMHeadStage::isPreparedWeightEligibleForShadowScreen(
        LMHeadShadowScreenPolicy policy,
        PreparedWeightStore *store,
        const std::optional<PreparedWeightRef> &ref,
        int serial_equivalent_partition_width,
        const TensorBase *bias_tensor)
    {
        if (policy != LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt ||
            serial_equivalent_partition_width != 0 ||
            bias_tensor != nullptr ||
            !store || !ref.has_value() || !store->contains(*ref))
        {
            return false;
        }
        ITensorGemm *gemm = store->gemmKernel(*ref);
        auto *provider = dynamic_cast<ILMHeadShadowProvider *>(gemm);
        if (!provider)
            return false;
        const auto src = provider->queryLMHeadShadowSource();
        return src.has_value() && src->eligible();
    }

    GraphLaunchPreparationPolicy LMHeadStage::graphLaunchPreparationPolicy() const
    {
        if (params_.fused_shard_local_argmax.has_value() &&
            (params_.device_id.is_rocm() || params_.device_id.is_cuda()))
            return GraphLaunchPreparationPolicy::CaptureOnly;
        return GraphLaunchPreparationPolicy::None;
    }

    bool LMHeadStage::prepareGraphLaunch(IDeviceContext *ctx, void *stream)
    {
        (void)ctx;
        if (stream)
            setGPUStream(stream);
        if (!params_.fused_shard_local_argmax.has_value() ||
            (!params_.device_id.is_rocm() && !params_.device_id.is_cuda()))
            return true;

#if defined(HAVE_ROCM) || defined(HAVE_CUDA)
        if (isGraphCaptureActive())
        {
            LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Cannot initialize fused shard-local argmax completion counter during graph capture");
            return false;
        }
        void *effective_stream = stream ? stream : gpuStream();
        if (!effective_stream)
        {
            LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Fused shard-local argmax preparation requires an explicit non-null GPU stream");
            return false;
        }
        setGPUStream(effective_stream);

        ITensorGemm *lm_gemm = resolvePreparedKernel("LMHeadStage::prepareGraphLaunch");
        bool has_fused_quant_kernel = false;
#ifdef HAVE_ROCM
        if (params_.device_id.is_rocm() && dynamic_cast<rocm::ROCmQuantisedGemmKernel *>(lm_gemm) != nullptr)
            has_fused_quant_kernel = true;
#endif
#ifdef HAVE_CUDA
        if (params_.device_id.is_cuda() && dynamic_cast<cuda::CUDAQuantisedGemmKernel *>(lm_gemm) != nullptr)
            has_fused_quant_kernel = true;
#endif
        if (!has_fused_quant_kernel)
        {
            // Non-quantized (floating) LM heads execute the general two-stage route.
            fused_completion_state_.reset();
            return true;
        }

        if (!bound_workspace_ ||
            !bound_workspace_->hasBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION) ||
            bound_workspace_->getBufferSize(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION) < sizeof(uint32_t))
        {
            LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Bound workspace missing admitted "
                      << GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION);
            return false;
        }

        auto *counter_device = static_cast<uint32_t *>(
            bound_workspace_->getBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION));
        if (!counter_device)
        {
            LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Null completion counter device pointer");
            return false;
        }

        const auto &fused_cfg = *params_.fused_shard_local_argmax;
        const bool need_shadow = (fused_cfg.shadow_phase != ShadowScreenPhase::Disabled);

        const uint64_t generation = bound_workspace_->id();
        const bool base_ready =
            fused_completion_state_ &&
            fused_completion_state_->workspace == bound_workspace_ &&
            fused_completion_state_->generation == generation &&
            fused_completion_state_->counter_device == counter_device &&
            fused_completion_state_->lease != nullptr;
        if (base_ready && (!need_shadow || fused_completion_state_->shadow_ready))
        {
            return true;
        }

        std::unique_ptr<FusedCompletionState> state =
            base_ready ? std::move(fused_completion_state_) : std::make_unique<FusedCompletionState>();
        if (!base_ready)
        {
            auto lease = bound_workspace_->retainBuffer(
                GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION, 0, sizeof(uint32_t));
            const std::vector<std::byte> zeros(sizeof(uint32_t), std::byte{0});
            // One-time cold zero-publication; every fused launch self-resets the counter on its last arriving CTA.
            TransferEngine::instance().initializeWorkspaceMetadata(*lease, zeros, effective_stream);

            state->workspace = bound_workspace_;
            state->generation = generation;
            state->counter_device = counter_device;
            state->lease = std::move(lease);
        }

        if (need_shadow)
        {
            const auto ws_bytes = computeLMHeadShadowWorkspaceBytes(params_.vocab_size);
            if (!params_.prepared_store || !params_.prepared_ref.has_value())
            {
                LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Track 70 shadow screen requires PreparedWeightStore and PreparedWeightRef");
                return false;
            }
            if (!bound_workspace_->hasBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_UB) ||
                bound_workspace_->getBufferSize(GemmWorkspaceBuffers::LM_HEAD_SHADOW_UB) < ws_bytes.ub_bytes ||
                !bound_workspace_->hasBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_SURVIVOR_IDS) ||
                bound_workspace_->getBufferSize(GemmWorkspaceBuffers::LM_HEAD_SHADOW_SURVIVOR_IDS) < ws_bytes.survivor_ids_bytes ||
                !bound_workspace_->hasBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL) ||
                bound_workspace_->getBufferSize(GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL) < ws_bytes.control_bytes ||
                !bound_workspace_->hasBuffer(kLMHeadDraftShortlistBufferName) ||
                bound_workspace_->getBufferSize(kLMHeadDraftShortlistBufferName) < ws_bytes.draft_shortlist_bytes)
            {
                LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Bound workspace missing admitted Track 70/77 shadow buffers (vocab="
                          << params_.vocab_size << ")");
                return false;
            }

            auto *shadow_ctrl = static_cast<uint32_t *>(
                bound_workspace_->getBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL));
            auto *draft_shortlist_ptr = static_cast<int32_t *>(
                bound_workspace_->getBuffer(kLMHeadDraftShortlistBufferName));
            if (!shadow_ctrl || !draft_shortlist_ptr)
            {
                LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Null Track 70/77 shadow control or shortlist pointer");
                return false;
            }
            auto shadow_lease = bound_workspace_->retainBuffer(
                GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL, 0, ws_bytes.control_bytes);
            auto draft_shortlist_lease = bound_workspace_->retainBuffer(
                kLMHeadDraftShortlistBufferName, 0, ws_bytes.draft_shortlist_bytes);
            const std::vector<std::byte> ctrl_zeros(ws_bytes.control_bytes, std::byte{0});
            TransferEngine::instance().initializeWorkspaceMetadata(*shadow_lease, ctrl_zeros, effective_stream);

            const auto shadow_view = params_.prepared_store->getOrBuildLMHeadShadow(
                *params_.prepared_ref, effective_stream);
            if (!shadow_view.has_value() || !shadow_view->valid())
            {
                LOG_ERROR("[LMHeadStage::prepareGraphLaunch] Failed to materialize PMA-owned Track 70 shadow weights");
                return false;
            }

            state->shadow_control_device = shadow_ctrl;
            state->shadow_control_lease = std::move(shadow_lease);
            state->draft_shortlist_device = draft_shortlist_ptr;
            state->draft_shortlist_lease = std::move(draft_shortlist_lease);
            state->shadow_view = *shadow_view;
            state->shadow_ready = true;
        }

        fused_completion_state_ = std::move(state);
        return true;
#else
        return true;
#endif
    }

    uint64_t LMHeadStage::graphCaptureVariantSignature() const
    {
        if (!params_.fused_shard_local_argmax.has_value())
            return 0;
        uint64_t signature = 0x4C4D484152474D58ULL;
        const auto mix = [&](uint64_t value)
        {
            signature ^= value + 0x9e3779b97f4a7c15ULL + (signature << 6) + (signature >> 2);
        };
        const auto &fused = *params_.fused_shard_local_argmax;
        mix(static_cast<uint64_t>(params_.device_id.type));
        mix(static_cast<uint64_t>(params_.device_id.ordinal));
        mix(static_cast<uint64_t>(params_.seq_len));
        mix(static_cast<uint64_t>(params_.d_model));
        mix(static_cast<uint64_t>(params_.vocab_size));
        mix(static_cast<uint64_t>(params_.serial_equivalent_partition_width));
        mix(reinterpret_cast<std::uintptr_t>(params_.hidden_states));
        mix(reinterpret_cast<std::uintptr_t>(params_.lm_head_weight));
        mix(reinterpret_cast<std::uintptr_t>(params_.logits));
        mix(reinterpret_cast<std::uintptr_t>(params_.bias_tensor));
        mix(reinterpret_cast<std::uintptr_t>(fused.pairs_output));
        mix(static_cast<uint64_t>(fused.vocab_offset));
        mix(reinterpret_cast<std::uintptr_t>(fused.argmax_partial_values_device));
        mix(reinterpret_cast<std::uintptr_t>(fused.argmax_partial_indices_device));
        mix(static_cast<uint64_t>(fused.argmax_partial_capacity));
        mix(static_cast<uint64_t>(fused.pairs_output_buffer_id));
        mix(static_cast<uint64_t>(params_.lm_head_shadow_screen_policy));
        mix(static_cast<uint64_t>(fused.shadow_phase));
        mix(static_cast<uint64_t>(fused.shadow_seed_participants));
        mix(static_cast<uint64_t>(fused.shadow_gather_offset_floats));
        mix(static_cast<uint64_t>(fused.draft_shortlist_prefix_cols));
        mix(static_cast<uint64_t>(fused.draft_shortlist_min_extra));
#ifdef HAVE_ROCM
        mix(static_cast<uint64_t>(fused.rocm_fused_peer_push_allgather ? 1u : 0u));
        if (fused.rocm_fused_peer_push_allgather)
        {
            mix(static_cast<uint64_t>(fused.rocm_fused_allgather_offset_floats));
            mix(reinterpret_cast<std::uintptr_t>(fused.rocm_peer_push_binding.endpoints));
            mix(reinterpret_cast<std::uintptr_t>(fused.rocm_peer_push_binding.abort));
            mix(static_cast<uint64_t>(fused.rocm_peer_push_binding.rank));
            mix(static_cast<uint64_t>(fused.rocm_peer_push_binding.layout.participants));
            mix(static_cast<uint64_t>(fused.rocm_peer_push_binding.layout.blocks));
            mix(static_cast<uint64_t>(fused.rocm_peer_push_binding.layout.bank_elements));
            mix(static_cast<uint64_t>(fused.rocm_peer_push_binding.layout.flag_stride));
        }
#endif
        mix(static_cast<uint64_t>(fused.pack_shard_top2_confidence ? 1u : 0u));
        if (fused_completion_state_ && fused_completion_state_->shadow_ready)
        {
            mix(reinterpret_cast<std::uintptr_t>(fused_completion_state_->shadow_view.shadow_q4_qs));
            mix(reinterpret_cast<std::uintptr_t>(fused_completion_state_->shadow_control_device));
            mix(reinterpret_cast<std::uintptr_t>(fused_completion_state_->draft_shortlist_device));
        }
        return signature ? signature : 1ULL;
    }

    void LMHeadStage::unbindWorkspace()
    {
        fused_completion_state_.reset();
        if (retained_cpu_state_)
        {
            if (retained_cpu_state_->compact_result_ptr)
                retained_cpu_state_->compact_result_ptr->magic = 0;
            retained_cpu_state_->compact_result_ptr = nullptr;
            retained_cpu_state_->draft_shortlist_ptr = nullptr;
        }
        IWorkspaceConsumerStage::unbindWorkspace();
    }

    void LMHeadStage::resetSessionState()
    {
        IComputeStage::resetSessionState();
        if (retained_cpu_state_)
        {
            if (retained_cpu_state_->compact_result_ptr)
            {
                retained_cpu_state_->compact_result_ptr->magic = 0;
                retained_cpu_state_->compact_result_ptr->producer_tag = 0;
            }
            retained_cpu_state_->shadow_engine.resetSparseInitState();
        }
    }

    void LMHeadStage::resetSessionStatePreservingCapturedReplay()
    {
        IComputeStage::resetSessionStatePreservingCapturedReplay();
        if (retained_cpu_state_)
        {
            if (retained_cpu_state_->compact_result_ptr)
                retained_cpu_state_->compact_result_ptr->magic = 0;
            // BufferArena overlays MTP_LOGITS_GATHERED with non-concurrent verifier graphs,
            // so re-establish the `-inf` background whenever replay state resets.
            retained_cpu_state_->shadow_engine.resetSparseInitState();
        }
    }

    void LMHeadStage::resetSessionStatePreservingLazyInitialization()
    {
        IComputeStage::resetSessionStatePreservingLazyInitialization();
        if (retained_cpu_state_)
        {
            if (retained_cpu_state_->compact_result_ptr)
            {
                retained_cpu_state_->compact_result_ptr->magic = 0;
                retained_cpu_state_->compact_result_ptr->producer_tag = 0;
            }
            retained_cpu_state_->shadow_engine.resetSparseInitState();
        }
    }

    IComputeStage::CPURetainedTeamMode LMHeadStage::cpuRetainedTeamMode() const noexcept
    {
        const bool static_single_verifier_row =
            !params_.verifier_row_range.has_value() ||
            (params_.verifier_row_range->physicalRows() == 1 &&
             params_.verifier_row_range->capacity() == 1 &&
             params_.verifier_row_range->countOwner() == nullptr);
        const bool supported_verifier_rows =
            params_.seq_len >= 2 && params_.seq_len <= 16 &&
            (params_.compute_all_positions || params_.verifier_row_range.has_value());
        const bool supported_prefill_last_row =
            !params_.device_id.is_gpu() &&
            params_.seq_len > 1 &&
            !params_.compute_all_positions &&
            !params_.verifier_row_range.has_value() &&
            !params_.fused_shard_local_argmax.has_value() &&
            !params_.cpu_verifier_compact_argmax.has_value() &&
            params_.effective_last_row_idx < params_.seq_len;
        const bool has_cpu_shadow =
            !params_.device_id.is_gpu() &&
            (params_.seq_len == 1 || supported_prefill_last_row) &&
            params_.cpu_shadow_screen.has_value() &&
            cpu::lm_head_shadow::isShadowModeUsingQ4Slab(params_.cpu_shadow_screen->mode);
        const bool has_cpu_verifier_shadow =
            !params_.device_id.is_gpu() &&
            supported_verifier_rows &&
            params_.cpu_verifier_compact_argmax.has_value() &&
            params_.cpu_verifier_compact_argmax->use_exact_certified_shadow &&
            params_.cpu_verifier_compact_argmax->pairs_output != nullptr;
        if (params_.device_id.is_gpu() ||
            !(params_.seq_len == 1 || supported_verifier_rows || supported_prefill_last_row) ||
            (params_.seq_len == 1 && !static_single_verifier_row) ||
            params_.bias_tensor != nullptr ||
            (!supported_prefill_last_row && params_.effective_last_row_idx > 0) ||
            !params_.hidden_states || !params_.lm_head_weight || !params_.logits ||
            params_.hidden_states->native_type() != TensorType::FP32 ||
            params_.logits->native_type() != TensorType::FP32 ||
            !params_.prepared_store || !params_.prepared_ref.has_value() ||
            (!bound_workspace_ && !has_cpu_shadow && !has_cpu_verifier_shadow))
        {
            return CPURetainedTeamMode::None;
        }
        if (!native_quantised_formats::forQuantType(tensorTypeName(params_.lm_head_weight->native_type())))
            return CPURetainedTeamMode::None;
        const auto *w_base = dynamic_cast<const TensorBase *>(params_.lm_head_weight);
        if (!w_base)
            return CPURetainedTeamMode::None;
        return CPURetainedTeamMode::CollectiveTeam;
    }

    void LMHeadStage::prepareForRetainedTeam(IDeviceContext *)
    {
        if (cpuRetainedTeamMode() != CPURetainedTeamMode::CollectiveTeam)
        {
            if (retained_cpu_state_)
                retained_cpu_state_->ready = false;
            return;
        }
        if (!retained_cpu_state_)
            retained_cpu_state_ = std::make_unique<RetainedCPUSingleRowState>();
        retained_cpu_state_->ready = false;
        retained_cpu_state_->shadow_ready = false;
        retained_cpu_state_->native_compact_argmax_ready = false;
        retained_cpu_state_->verifier_shadow_ready = false;
        retained_cpu_state_->multi_row_verifier = false;
        retained_cpu_state_->kernel = nullptr;
        retained_cpu_state_->hidden_base = nullptr;
        retained_cpu_state_->logits_base = nullptr;
        retained_cpu_state_->gathered_base = nullptr;
        retained_cpu_state_->verifier_pairs_base = nullptr;
        retained_cpu_state_->draft_shortlist_ptr = nullptr;
        retained_cpu_state_->draft_shortlist_max_extra = 0;
        retained_cpu_state_->compact_result_ptr = nullptr;

        ITensorGemm *lm_gemm = resolvePreparedKernel("LMHeadStage");
        auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(lm_gemm);
        if (!native_kernel)
            return;
        const auto *hidden_base = dynamic_cast<const TensorBase *>(params_.hidden_states);
        auto *logits_base = dynamic_cast<TensorBase *>(params_.logits);
        if (!hidden_base || !logits_base)
            return;
        if (bound_workspace_ &&
            bound_workspace_->hasBuffer(cpu::lm_head_shadow::kLMHeadCPUShadowCompactResultBufferName) &&
            bound_workspace_->getBufferSize(cpu::lm_head_shadow::kLMHeadCPUShadowCompactResultBufferName) >=
                sizeof(cpu::lm_head_shadow::CPULMHeadShadowCompactResult))
        {
            retained_cpu_state_->compact_result_ptr =
                static_cast<cpu::lm_head_shadow::CPULMHeadShadowCompactResult *>(
                    bound_workspace_->getBuffer(
                        cpu::lm_head_shadow::kLMHeadCPUShadowCompactResultBufferName));
            retained_cpu_state_->compact_result_ptr->magic = 0;
            retained_cpu_state_->compact_result_ptr->producer_tag = 0;
        }
        const bool single_row_prefill =
            params_.seq_len > 1 && !params_.compute_all_positions && !params_.verifier_row_range.has_value();
        if (params_.seq_len == 1 || single_row_prefill)
        {
            if (params_.cpu_shadow_screen.has_value() &&
                cpu::lm_head_shadow::isShadowModeUsingQ4Slab(params_.cpu_shadow_screen->mode))
            {
                const auto &scfg = *params_.cpu_shadow_screen;
                const auto mode = static_cast<cpu::lm_head_shadow::CPULMHeadShadowMode>(scfg.mode);
                const bool need_ub = (mode == cpu::lm_head_shadow::CPULMHeadShadowMode::ExactCertified);
                const int max_threads = std::max(1, omp_get_max_threads());
                if (retained_cpu_state_->shadow_engine.prepare(
                        native_kernel->packedWeights(), max_threads, need_ub))
                {
                    retained_cpu_state_->kernel = native_kernel;
                    retained_cpu_state_->hidden_base = hidden_base;
                    retained_cpu_state_->logits_base = logits_base;
                    retained_cpu_state_->gathered_base = scfg.gathered_logits
                        ? dynamic_cast<TensorBase *>(scfg.gathered_logits)
                        : nullptr;
                    if (bound_workspace_ && bound_workspace_->hasBuffer(kLMHeadDraftShortlistBufferName))
                    {
                        const size_t ws_sz = bound_workspace_->getBufferSize(kLMHeadDraftShortlistBufferName);
                        if (ws_sz >= sizeof(std::int32_t) * 2u)
                        {
                            retained_cpu_state_->draft_shortlist_ptr = static_cast<const std::int32_t *>(
                                bound_workspace_->getBuffer(kLMHeadDraftShortlistBufferName));
                            retained_cpu_state_->draft_shortlist_max_extra = std::min(
                                kLMHeadDraftShortlistMaxExtraCols,
                                static_cast<int>(ws_sz / sizeof(std::int32_t)) - 1);
                        }
                    }
                    retained_cpu_state_->shadow_ready = true;
                    retained_cpu_state_->ready = true;
                    return;
                }
            }
            if (!bound_workspace_ ||
                !native_kernel->prepareSingleRowRetainedBinding(
                    hidden_base, logits_base, nullptr,
                    params_.vocab_size, params_.d_model,
                    /*two_term=*/false, bound_workspace_,
                    retained_cpu_state_->binding,
                    params_.serial_equivalent_partition_width))
            {
                return;
            }
            retained_cpu_state_->kernel = native_kernel;
            retained_cpu_state_->hidden_base = hidden_base;
            retained_cpu_state_->logits_base = logits_base;
            retained_cpu_state_->native_compact_argmax_ready =
                params_.cpu_shadow_screen.has_value() &&
                params_.cpu_shadow_screen->mode ==
                    static_cast<std::uint8_t>(cpu::lm_head_shadow::CPULMHeadShadowMode::NativeCompactArgmax);
            retained_cpu_state_->ready = true;
            return;
        }
        retained_cpu_state_->kernel = native_kernel;
        retained_cpu_state_->hidden_base = hidden_base;
        retained_cpu_state_->logits_base = logits_base;
        if (params_.cpu_verifier_compact_argmax.has_value() &&
            params_.cpu_verifier_compact_argmax->pairs_output != nullptr)
        {
            retained_cpu_state_->verifier_pairs_base =
                dynamic_cast<TensorBase *>(params_.cpu_verifier_compact_argmax->pairs_output);
            if (params_.cpu_verifier_compact_argmax->use_exact_certified_shadow &&
                retained_cpu_state_->verifier_pairs_base != nullptr &&
                params_.seq_len >= 2 &&
                params_.seq_len <= cpu::lm_head_shadow::CPULMHeadShadowEngine::kMaxMultiRows)
            {
                const int max_threads = std::max(1, omp_get_max_threads());
                if (retained_cpu_state_->shadow_engine.prepare(
                        native_kernel->packedWeights(), max_threads,
                        /*allocate_ub_buffer=*/true, /*max_rows=*/params_.seq_len))
                {
                    retained_cpu_state_->verifier_shadow_ready = true;
                }
            }
        }
        retained_cpu_state_->multi_row_verifier = true;
        retained_cpu_state_->ready = true;
    }

    bool LMHeadStage::validatePreparedWeights(std::string *error) const
    {
        if (!params_.lm_head_weight)
            return true;
        if (!params_.prepared_store || !params_.prepared_ref.has_value())
        {
            if (error)
                *error = "LMHeadStage requires PreparedWeightStore and PreparedWeightRef";
            return false;
        }
        if (!params_.prepared_store->contains(params_.prepared_ref.value()))
        {
            if (error)
                *error = "LMHeadStage PreparedWeightRef is not present in PreparedWeightStore";
            return false;
        }
        return true;
    }

    ITensorGemm *LMHeadStage::resolvePreparedKernel(const char *caller)
    {
        if (cached_gemm_)
            return cached_gemm_;
        if (!params_.prepared_store || !params_.prepared_ref.has_value())
        {
            LOG_ERROR("[" << caller << "] PreparedWeightStore and PreparedWeightRef are required for LM head GEMM resolution");
            return nullptr;
        }

        cached_gemm_ = params_.prepared_store->gemmKernel(params_.prepared_ref.value());
        if (!cached_gemm_)
        {
            LOG_ERROR("[" << caller << "] PreparedWeightRef was provided but no GEMM kernel was found in PreparedWeightStore");
        }
        return cached_gemm_;
    }

    int LMHeadStage::activationRowOffsetForLogits() const
    {
        if (params_.effective_last_row_idx >= 0)
            return params_.effective_last_row_idx;
        return (params_.seq_len > 1) ? (params_.seq_len - 1) : 0;
    }

    bool LMHeadStage::execute(IDeviceContext *ctx)
    {
        if (llaminar::v2::inLexicalWorkshare() &&
            retained_cpu_state_ && retained_cpu_state_->ready && retained_cpu_state_->kernel)
        {
            if (retained_cpu_state_->shadow_ready && params_.cpu_shadow_screen.has_value())
            {
                const int row_offset = (params_.seq_len > 1 && !params_.compute_all_positions)
                    ? activationRowOffsetForLogits() : 0;
                if (row_offset < 0 || row_offset >= params_.seq_len)
                    return false;
                const auto &scfg = *params_.cpu_shadow_screen;
                cpu::lm_head_shadow::CPULMHeadShadowRequest sreq{};
                sreq.mode = static_cast<cpu::lm_head_shadow::CPULMHeadShadowMode>(scfg.mode);
                sreq.hidden = retained_cpu_state_->hidden_base->data() +
                    static_cast<size_t>(row_offset) * static_cast<size_t>(params_.d_model);
                sreq.local_logits = retained_cpu_state_->logits_base->mutable_data();
                sreq.gathered_logits = retained_cpu_state_->gathered_base
                    ? retained_cpu_state_->gathered_base->mutable_data()
                    : nullptr;
                sreq.vocab_offset = scfg.vocab_offset;
                sreq.full_vocab = scfg.full_vocab;
                sreq.prefix_cols = scfg.prefix_cols;
                sreq.extra_shortlist_buf = retained_cpu_state_->draft_shortlist_ptr;
                sreq.extra_shortlist_max = retained_cpu_state_->draft_shortlist_max_extra;
                sreq.fallback_extra_cols = scfg.fallback_extra_cols;
                sreq.tp_ctx = scfg.tp_ctx;
                sreq.refine_top_k = scfg.refine_top_k;
                sreq.serial_partition_width = params_.serial_equivalent_partition_width;
                sreq.compact_result = retained_cpu_state_->compact_result_ptr;
                sreq.compact_producer_tag = scfg.compact_producer_tag;
                sreq.skip_dense_logits_write = scfg.skip_dense_logits_write;
                return retained_cpu_state_->shadow_engine.executeInTeam(
                    retained_cpu_state_->kernel->packedWeights(), sreq);
            }
            if (omp_get_thread_num() == 0 && retained_cpu_state_->compact_result_ptr)
            {
                retained_cpu_state_->compact_result_ptr->magic = 0;
                retained_cpu_state_->compact_result_ptr->producer_tag = 0;
            }
            if (!retained_cpu_state_->multi_row_verifier)
            {
                auto binding = retained_cpu_state_->binding;
                if (params_.seq_len > 1 && retained_cpu_state_->hidden_base)
                {
                    const int row_offset = activationRowOffsetForLogits();
                    if (row_offset < 0 || row_offset >= params_.seq_len)
                        return false;
                    binding.input = retained_cpu_state_->hidden_base->data() +
                        static_cast<size_t>(row_offset) * static_cast<size_t>(params_.d_model);
                }
                retained_cpu_state_->kernel->executeSingleRowInTeam(binding);
                if (retained_cpu_state_->native_compact_argmax_ready &&
                    params_.cpu_shadow_screen.has_value() &&
                    retained_cpu_state_->logits_base != nullptr)
                {
                    cpu::retainedTeamBarrier();
                    const auto &scfg = *params_.cpu_shadow_screen;
                    const bool ok = cpu::lm_head_shadow::executeCPUVerifierCompactArgmaxInTeam(
                        retained_cpu_state_->logits_base->data(),
                        1,
                        params_.vocab_size,
                        scfg.vocab_offset,
                        scfg.tp_ctx,
                        retained_cpu_state_->native_compact_pair.data(),
                        retained_cpu_state_->verifier_argmax_scratch);
                    if (ok && omp_get_thread_num() == 0 && retained_cpu_state_->compact_result_ptr)
                    {
                        auto *cr = retained_cpu_state_->compact_result_ptr;
                        cr->magic = cpu::lm_head_shadow::CPULMHeadShadowCompactResult::kValidMagic;
                        cr->producer_tag = scfg.compact_producer_tag;
                        cr->local_count = 0;
                        cr->local_vocab_limit = params_.vocab_size;
                        cr->gathered_count = 0;
                        cr->gathered_vocab_limit = scfg.full_vocab;
                        cr->global_top1_val = retained_cpu_state_->native_compact_pair[0];
                        cr->global_top1_id = std::bit_cast<std::int32_t>(
                            retained_cpu_state_->native_compact_pair[1]);
                        cr->global_top2_val = -std::numeric_limits<float>::infinity();
                    }
                    return ok;
                }
                return true;
            }
            const int lm_m = params_.seq_len;
            auto original_rows = params_.verifier_row_range;
            if (!original_rows)
                original_rows = DeviceRowRange::fullyActive(lm_m);
            const int live_rows = original_rows->activeRowsFor(
                original_rows->countOwner() ? *original_rows->countOwner() : original_rows->countCapacity());
            bool ok = false;
            const char *route_tag = "grouped";
            if (retained_cpu_state_->verifier_shadow_ready &&
                params_.cpu_verifier_compact_argmax.has_value() &&
                retained_cpu_state_->verifier_pairs_base != nullptr &&
                live_rows >= 1 && live_rows <= lm_m)
            {
                const auto &vcfg = *params_.cpu_verifier_compact_argmax;
                cpu::lm_head_shadow::CPULMHeadShadowMultiRowRequest mreq{};
                mreq.hidden = retained_cpu_state_->hidden_base->data();
                mreq.live_rows = live_rows;
                mreq.vocab_offset = vcfg.vocab_offset;
                mreq.full_vocab = vcfg.full_vocab;
                mreq.tp_ctx = vcfg.tp_ctx;
                mreq.pairs_output = retained_cpu_state_->verifier_pairs_base->mutable_data();
                ok = retained_cpu_state_->shadow_engine.executeMultiRowExactInTeam(
                    retained_cpu_state_->kernel->packedWeights(), mreq);
                route_tag = "cpu_exact_shadow_multirow";
            }
            else
            {
                if (live_rows >= 2 &&
                    retained_cpu_state_->kernel->multiply_lm_head_verifier_rows_cpu(
                        retained_cpu_state_->hidden_base, retained_cpu_state_->logits_base,
                        lm_m, live_rows, params_.vocab_size, params_.d_model, nullptr,
                        params_.serial_equivalent_partition_width, bound_workspace_))
                {
                    ok = true;
                    route_tag = "grouped_cpu_multirow";
                }
                else
                {
                    auto partition_scope = beginOutputPartitionScope(retained_cpu_state_->kernel);
                    auto verifier_rows = retained_cpu_state_->kernel->beginVerifierDecodeEquivalentScope(original_rows);
                    std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                        {retained_cpu_state_->kernel, retained_cpu_state_->logits_base,
                         params_.vocab_size, nullptr, "lm_head"}};
                    ok = retained_cpu_state_->kernel->multiply_fused_verifier_rows_decode_equivalent(
                        retained_cpu_state_->hidden_base,
                        projections,
                        lm_m,
                        params_.d_model,
                        params_.mpi_ctx,
                        bound_workspace_);
                }
                if (ok && params_.cpu_verifier_compact_argmax.has_value() &&
                    retained_cpu_state_->verifier_pairs_base != nullptr)
                {
                    const auto &vcfg = *params_.cpu_verifier_compact_argmax;
                    ok = cpu::lm_head_shadow::executeCPUVerifierCompactArgmaxInTeam(
                        retained_cpu_state_->logits_base->data(),
                        live_rows,
                        params_.vocab_size,
                        vcfg.vocab_offset,
                        vcfg.tp_ctx,
                        retained_cpu_state_->verifier_pairs_base->mutable_data(),
                        retained_cpu_state_->verifier_argmax_scratch);
                }
            }
            if (ok && omp_get_thread_num() == 0)
            {
                PerfStatsCollector::addCounter(
                    "mtp",
                    "lm_head_grouped_decode_equivalent_verifier_prefill_rows",
                    static_cast<double>(lm_m),
                    {},
                    params_.device_id.to_string(),
                    {{"route", route_tag}});
            }
            return ok;
        }

        ScopedGemmContext gemm_ctx(GemmContext::LM_HEAD);

        LOG_TRACE("[LMHeadStage] Execute: seq_len=" << params_.seq_len
                                                    << " d_model=" << params_.d_model
                                                    << " vocab_size=" << params_.vocab_size);

        // Validate inputs
        if (!ensureRequiredPointers("LMHeadStage", {
                                                       {"hidden_states", params_.hidden_states},
                                                       {"lm_head_weight", params_.lm_head_weight},
                                                       {"logits", params_.logits},
                                                   }))
        {
            return false;
        }

        if (params_.seq_len <= 0 || params_.d_model <= 0 || params_.vocab_size <= 0)
        {
            LOG_ERROR("[LMHeadStage] Invalid dimensions");
            return false;
        }

        // Cast ITensor* to TensorBase* (works for both CPU and GPU tensor types)
        auto *hidden_states = requireTensorBasePtr(params_.hidden_states, "hidden_states");
        auto *lm_head_weight = requireTensorBasePtr(params_.lm_head_weight, "lm_head_weight");
        auto *logits = requireTensorBasePtr(params_.logits, "logits");
        if (!hidden_states || !lm_head_weight || !logits)
        {
            LOG_ERROR("[LMHeadStage] Failed to cast tensors to TensorBase");
            return false;
        }

        // Get or create GEMM kernel for LM head weight
        // CRITICAL: Use DeviceId overload (not DeviceType) to ensure correct GPU ordinal
        // Using DeviceType alone would default to ROCm:0 even when running on ROCm:1
        LOG_TRACE("[LMHeadStage] Requesting kernel with device_id=" << params_.device_id.toKernelDeviceIndex()
                                                                    << " (is_rocm=" << params_.device_id.is_rocm()
                                                                    << ", rocm_ordinal=" << (params_.device_id.is_rocm() ? params_.device_id.rocm_ordinal() : -1) << ")"
                                                                    << " lm_head_weight=" << (void *)lm_head_weight
                                                                    << " shape=" << lm_head_weight->shape()[0] << "x" << lm_head_weight->shape()[1]);

        ITensorGemm *lm_gemm = resolvePreparedKernel("LMHeadStage");
        LOG_TRACE("[LMHeadStage] Got kernel=" << (void *)lm_gemm);
        if (!lm_gemm)
        {
            LOG_ERROR("[LMHeadStage] Failed to get/create LM head GEMM kernel");
            return false;
        }
        bindStageStream(lm_gemm);

        const auto output_partition_scope = beginOutputPartitionScope(lm_gemm);

        // LM head: logits = hidden @ lm_head^T + bias
        // hidden: [seq_len, d_model], lm_head: [vocab_size, d_model]
        // output: [seq_len, vocab_size]
        //
        // OPTIMIZATION: During prefill (seq_len > 1), only compute the last token's
        // logits. The sampler only reads vocab_size elements from the last token, so
        // computing all seq_len rows is wasted. This reduces:
        //   - GEMM compute by seq_len× (e.g., 596× for typical prompts)
        //   - D2H copy from seq_len × vocab_size × 4 bytes to 1 × vocab_size × 4 bytes
        //     (e.g., 345 MB → 608 KB for Qwen2.5-7B with vocab_size=152064)
        // The result is written to row 0 of the logits tensor.
        const int lm_m = params_.compute_all_positions
                             ? params_.seq_len
                             : ((params_.seq_len > 1) ? 1 : params_.seq_len);
        const int lm_activation_offset = params_.compute_all_positions ? 0 : activationRowOffsetForLogits();
        if (lm_activation_offset < 0 || lm_activation_offset >= params_.seq_len)
        {
            LOG_ERROR("[LMHeadStage] Invalid activation row offset " << lm_activation_offset
                                                                     << " for seq_len=" << params_.seq_len);
            return false;
        }

        if (params_.fused_shard_local_argmax.has_value())
        {
            const auto &fused = *params_.fused_shard_local_argmax;
            const bool allow_inplace_single_gpu_pairs =
                (fused.vocab_offset == 0) &&
                (fused.shadow_phase == ShadowScreenPhase::SingleStageFull ||
                 fused.shadow_phase == ShadowScreenPhase::DraftShortlistScreenAndSeed ||
                 fused.shadow_phase == ShadowScreenPhase::DraftScreenAndSeedUnrefined ||
                 fused.shadow_phase == ShadowScreenPhase::Disabled);
            if (!params_.device_id.is_gpu() || lm_m != 1 ||
                !fused.pairs_output ||
                (fused.pairs_output == params_.logits && !allow_inplace_single_gpu_pairs) ||
                fused.pairs_output->native_type() != TensorType::FP32 ||
                fused.pairs_output->size_bytes() < 2u * sizeof(float) ||
                fused.vocab_offset < 0 ||
                !fused.argmax_partial_values_device || !fused.argmax_partial_indices_device ||
                fused.argmax_partial_capacity < 1)
            {
                LOG_ERROR("[LMHeadStage] Invalid fused shard-local argmax contract"
                          << " m=" << lm_m << " vocab_offset=" << fused.vocab_offset
                          << " partial_capacity=" << fused.argmax_partial_capacity);
                return false;
            }

            auto *pairs_output = requireTensorBasePtr(fused.pairs_output, "pairs_output");
            if (!pairs_output)
                return false;

            void *const stream = requireGPUStream();
            if (!stream)
                return false;

            const auto pack_top2_if_requested = [&](int scan_count, bool indices_are_local) -> bool {
                if (!fused.pack_shard_top2_confidence)
                    return true;
                IBackend *backend = getBackendFor(params_.device_id);
                if (!backend || !pairs_output->gpu_data_ptr())
                {
                    LOG_ERROR("[LMHeadStage] Missing GPU backend or pairs_output for shard top-2 confidence pack");
                    return false;
                }
                if (!backend->enqueuePackShardTop2ConfidenceFromPartialsDevice(
                        pairs_output->gpu_data_ptr(),
                        fused.argmax_partial_values_device,
                        fused.argmax_partial_indices_device,
                        scan_count,
                        fused.vocab_offset,
                        indices_are_local,
                        params_.device_id.gpu_ordinal(),
                        stream))
                {
                    LOG_ERROR("[LMHeadStage] Shard top-2 confidence pack launch failed");
                    return false;
                }
                return true;
            };

            if (fused.shadow_phase != ShadowScreenPhase::Disabled)
            {
                auto *provider = dynamic_cast<ILMHeadShadowProvider *>(lm_gemm);
                if (!provider)
                {
                    LOG_ERROR("[LMHeadStage] Track 70 shadow phase wired for kernel without ILMHeadShadowProvider");
                    return false;
                }
                const bool shadow_ready =
                    fused_completion_state_ &&
                    fused_completion_state_->shadow_ready &&
                    bound_workspace_ &&
                    fused_completion_state_->workspace == bound_workspace_ &&
                    fused_completion_state_->generation == bound_workspace_->id() &&
                    fused_completion_state_->shadow_control_device ==
                        bound_workspace_->getBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL) &&
                    fused_completion_state_->shadow_control_lease != nullptr &&
                    fused_completion_state_->shadow_view.valid();
                if (!shadow_ready)
                {
                    if (isGraphCaptureActive())
                    {
                        LOG_ERROR("[LMHeadStage] Track 70 shadow weights/control were not prepared before graph capture");
                        return false;
                    }
                    if (!prepareGraphLaunch(ctx, stream))
                        return false;
                }

                LMHeadShadowLaunchWorkspace shadow_ws{};
                shadow_ws.d_A_int8 = static_cast<std::int8_t *>(
                    bound_workspace_->getBuffer(GemmWorkspaceBuffers::QUANT_A));
                shadow_ws.d_scales_A_blockwise = static_cast<float *>(
                    bound_workspace_->getBuffer(GemmWorkspaceBuffers::SCALES_A_BLOCKWISE));
                shadow_ws.d_ub = static_cast<float *>(
                    bound_workspace_->getBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_UB));
                shadow_ws.d_survivor_ids = static_cast<std::int32_t *>(
                    bound_workspace_->getBuffer(GemmWorkspaceBuffers::LM_HEAD_SHADOW_SURVIVOR_IDS));
                shadow_ws.d_control = fused_completion_state_->shadow_control_device;
                shadow_ws.d_partial_vals = fused.argmax_partial_values_device;
                shadow_ws.d_partial_idxs = fused.argmax_partial_indices_device;
                shadow_ws.partial_capacity = fused.argmax_partial_capacity;
                if (fused.shadow_phase == ShadowScreenPhase::DraftScreenAndSeedUnrefined)
                {
                    shadow_ws.draft_shortlist.skip_upper_bound_write = true;
                }
                else if (fused.shadow_phase == ShadowScreenPhase::DraftShortlistScreenAndSeed)
                {
                    shadow_ws.draft_shortlist.enabled = true;
                    shadow_ws.draft_shortlist.skip_upper_bound_write = true;
                    shadow_ws.draft_shortlist.prefix_cols = fused.draft_shortlist_prefix_cols;
                    shadow_ws.draft_shortlist.minimum_live_extra = fused.draft_shortlist_min_extra;
                    shadow_ws.draft_shortlist.extra_capacity = kLMHeadDraftShortlistMaxExtraCols;
                    shadow_ws.draft_shortlist.d_shortlist_buf = fused_completion_state_->draft_shortlist_device;
                }
                if (!shadow_ws.valid())
                {
                    LOG_ERROR("[LMHeadStage] Incomplete Track 70 shadow workspace pointers");
                    return false;
                }

                const auto &shadow_view = fused_completion_state_->shadow_view;
                if (fused.shadow_phase == ShadowScreenPhase::ScreenAndSeed ||
                    fused.shadow_phase == ShadowScreenPhase::SingleStageFull ||
                    fused.shadow_phase == ShadowScreenPhase::DraftScreenAndSeedUnrefined ||
                    fused.shadow_phase == ShadowScreenPhase::DraftShortlistScreenAndSeed)
                {
                    LMHeadShadowLaunchStatus st = LMHeadShadowLaunchStatus::Error;
#ifdef HAVE_ROCM
                    if (fused.rocm_fused_peer_push_allgather &&
                        (fused.shadow_phase == ShadowScreenPhase::ScreenAndSeed ||
                         fused.shadow_phase == ShadowScreenPhase::DraftScreenAndSeedUnrefined ||
                         fused.shadow_phase == ShadowScreenPhase::DraftShortlistScreenAndSeed) &&
                        params_.device_id.is_rocm())
                    {
                        auto *rocm_gemm = dynamic_cast<rocm::ROCmQuantisedGemmKernel *>(lm_gemm);
                        if (!rocm_gemm)
                        {
                            LOG_ERROR("[LMHeadStage] Fused ROCm shadow PeerPush AllGather requires ROCmQuantisedGemmKernel");
                            return false;
                        }
                        st = rocm_gemm->launchLMHeadShadowScreenAndSeedFusedAllGather(
                            hidden_states,
                            pairs_output,
                            params_.vocab_size,
                            params_.d_model,
                            lm_activation_offset,
                            fused.vocab_offset,
                            params_.bias_tensor,
                            shadow_view,
                            shadow_ws,
                            fused.rocm_peer_push_binding,
                            fused.rocm_fused_allgather_offset_floats,
                            bound_workspace_);
                    }
                    else
#endif
                    {
                        st = provider->launchLMHeadShadowScreenAndSeed(
                            hidden_states,
                            pairs_output,
                            params_.vocab_size,
                            params_.d_model,
                            lm_activation_offset,
                            fused.vocab_offset,
                            params_.bias_tensor,
                            shadow_view,
                            shadow_ws,
                            bound_workspace_);
                    }
                    if (st != LMHeadShadowLaunchStatus::Launched)
                    {
                        LOG_ERROR("[LMHeadStage] Track 70/77 ScreenAndSeed launch failed (status="
                                  << static_cast<int>(st) << ")");
                        return false;
                    }
                }
                if (fused.shadow_phase == ShadowScreenPhase::CompactAndRefine ||
                    fused.shadow_phase == ShadowScreenPhase::SingleStageFull)
                {
                    const int seed_participants =
                        (fused.shadow_phase == ShadowScreenPhase::SingleStageFull)
                            ? 1
                            : fused.shadow_seed_participants;
                    const int gather_offset_floats =
                        (fused.shadow_phase == ShadowScreenPhase::SingleStageFull)
                            ? 0
                            : fused.shadow_gather_offset_floats;
                    LMHeadShadowLaunchStatus st = LMHeadShadowLaunchStatus::Error;
#ifdef HAVE_ROCM
                    if (fused.rocm_fused_peer_push_allgather &&
                        fused.shadow_phase == ShadowScreenPhase::CompactAndRefine &&
                        params_.device_id.is_rocm())
                    {
                        auto *rocm_gemm = dynamic_cast<rocm::ROCmQuantisedGemmKernel *>(lm_gemm);
                        if (!rocm_gemm)
                        {
                            LOG_ERROR("[LMHeadStage] Fused ROCm shadow PeerPush AllGather requires ROCmQuantisedGemmKernel");
                            return false;
                        }
                        st = rocm_gemm->launchLMHeadShadowCompactAndRefineFusedAllGather(
                            pairs_output,
                            pairs_output,
                            params_.vocab_size,
                            params_.d_model,
                            seed_participants,
                            gather_offset_floats,
                            fused.vocab_offset,
                            shadow_view,
                            shadow_ws,
                            fused.rocm_peer_push_binding,
                            fused.rocm_fused_allgather_offset_floats,
                            bound_workspace_);
                    }
                    else
#endif
                    {
                        st = provider->launchLMHeadShadowCompactAndRefine(
                            pairs_output,
                            pairs_output,
                            params_.vocab_size,
                            params_.d_model,
                            seed_participants,
                            gather_offset_floats,
                            fused.vocab_offset,
                            shadow_view,
                            shadow_ws,
                            bound_workspace_);
                    }
                    if (st != LMHeadShadowLaunchStatus::Launched)
                    {
                        LOG_ERROR("[LMHeadStage] Track 70 CompactAndRefine launch failed (status="
                                  << static_cast<int>(st) << ")");
                        return false;
                    }
                }

                const bool draft_seed8_exact_partials =
                    (fused.shadow_phase == ShadowScreenPhase::DraftScreenAndSeedUnrefined ||
                     fused.shadow_phase == ShadowScreenPhase::DraftShortlistScreenAndSeed);
                const bool shadow_ub_valid =
                    (fused.shadow_phase == ShadowScreenPhase::CompactAndRefine ||
                     fused.shadow_phase == ShadowScreenPhase::SingleStageFull) &&
                    shadow_ws.d_ub != nullptr;
                if (fused.pack_shard_top2_confidence)
                {
                    if (draft_seed8_exact_partials)
                    {
                        if (!pack_top2_if_requested(std::min(8, fused.argmax_partial_capacity), /*indices_are_local=*/true))
                            return false;
                    }
                    else if (shadow_ub_valid)
                    {
                        IBackend *backend = getBackendFor(params_.device_id);
                        if (!backend || !pairs_output->gpu_data_ptr() ||
                            !backend->enqueuePackShardTop2ConfidenceFromPartialsDevice(
                                pairs_output->gpu_data_ptr(),
                                shadow_ws.d_ub,
                                /*partial_idxs_device=*/nullptr,
                                params_.vocab_size,
                                fused.vocab_offset,
                                /*indices_are_local=*/true,
                                params_.device_id.gpu_ordinal(),
                                stream))
                        {
                            LOG_ERROR("[LMHeadStage] Shadow-UB shard top-2 confidence pack launch failed");
                            return false;
                        }
                    }
                    else
                    {
                        if (!pack_top2_if_requested(0, /*indices_are_local=*/true))
                            return false;
                    }
                }
                gpuExecution().publish(pairs_output);
                if (logits->gpu_data_ptr() && logits != pairs_output)
                    gpuExecution().publish(logits);
                const char *phase_tag =
                    (fused.shadow_phase == ShadowScreenPhase::ScreenAndSeed)
                        ? "screen_and_seed"
                        : ((fused.shadow_phase == ShadowScreenPhase::CompactAndRefine)
                               ? "compact_and_refine"
                               : ((fused.shadow_phase == ShadowScreenPhase::DraftScreenAndSeedUnrefined)
                                      ? "draft_unrefined_q4"
                                      : ((fused.shadow_phase == ShadowScreenPhase::DraftShortlistScreenAndSeed)
                                             ? "draft_shortlist_q4"
                                             : "single_stage_full")));
                PerfStatsCollector::addCounter(
                    "lm_head",
                    "lm_head_shadow_screen_m1",
                    1.0,
                    "gemm",
                    params_.device_id.to_string(),
                    {{"phase", phase_tag}});
                return true;
            }

#ifdef HAVE_ROCM
            if (params_.device_id.is_rocm() &&
                params_.serial_equivalent_partition_width == 0 &&
                !params_.verifier_row_range.has_value())
            {
                if (auto *rocm_gemm = dynamic_cast<rocm::ROCmQuantisedGemmKernel *>(lm_gemm))
                {
                    const bool completion_ready =
                        fused_completion_state_ &&
                        bound_workspace_ &&
                        fused_completion_state_->workspace == bound_workspace_ &&
                        fused_completion_state_->generation == bound_workspace_->id() &&
                        fused_completion_state_->counter_device ==
                            bound_workspace_->getBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION) &&
                        fused_completion_state_->lease != nullptr;
                    if (!completion_ready)
                    {
                        if (isGraphCaptureActive())
                        {
                            LOG_ERROR("[LMHeadStage] Fused shard-local argmax completion counter was not prepared before graph capture");
                            return false;
                        }
                        if (!prepareGraphLaunch(ctx, stream))
                            return false;
                    }

                    const auto status = rocm_gemm->multiply_m1_fused_shard_local_argmax(
                        hidden_states,
                        pairs_output,
                        params_.vocab_size,
                        params_.d_model,
                        lm_activation_offset,
                        fused.vocab_offset,
                        params_.bias_tensor,
                        fused.argmax_partial_values_device,
                        fused.argmax_partial_indices_device,
                        fused.argmax_partial_capacity,
                        fused_completion_state_->counter_device,
                        bound_workspace_);
                    if (status == rocm::ROCmQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched)
                    {
                        if (!pack_top2_if_requested(0, /*indices_are_local=*/false))
                            return false;
                        gpuExecution().publish(pairs_output);
                        if (logits->gpu_data_ptr() && logits != pairs_output)
                            gpuExecution().publish(logits);
                        PerfStatsCollector::addCounter(
                            "lm_head",
                            "rocm_fused_shard_local_argmax",
                            1.0,
                            "gemm",
                            params_.device_id.to_string(),
                            {{"route", "fused_q8_slab"}});
                        return true;
                    }
                    if (status == rocm::ROCmQuantisedGemmKernel::FusedShardLocalArgmaxStatus::Error)
                    {
                        LOG_ERROR("[LMHeadStage] Fused ROCm Q8_0 slab LM-head + shard-local argmax failed");
                        return false;
                    }
                }
            }
#endif

#ifdef HAVE_CUDA
            if (params_.device_id.is_cuda() &&
                params_.serial_equivalent_partition_width == 0 &&
                !params_.verifier_row_range.has_value())
            {
                if (auto *cuda_gemm = dynamic_cast<cuda::CUDAQuantisedGemmKernel *>(lm_gemm))
                {
                    const bool completion_ready =
                        fused_completion_state_ &&
                        bound_workspace_ &&
                        fused_completion_state_->workspace == bound_workspace_ &&
                        fused_completion_state_->generation == bound_workspace_->id() &&
                        fused_completion_state_->counter_device ==
                            bound_workspace_->getBuffer(GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION) &&
                        fused_completion_state_->lease != nullptr;
                    if (!completion_ready)
                    {
                        if (isGraphCaptureActive())
                        {
                            LOG_ERROR("[LMHeadStage] Fused shard-local argmax completion counter was not prepared before graph capture");
                            return false;
                        }
                        if (!prepareGraphLaunch(ctx, stream))
                            return false;
                    }

                    const auto status = cuda_gemm->multiply_m1_fused_shard_local_argmax(
                        hidden_states,
                        pairs_output,
                        params_.vocab_size,
                        params_.d_model,
                        lm_activation_offset,
                        fused.vocab_offset,
                        params_.bias_tensor,
                        fused.argmax_partial_values_device,
                        fused.argmax_partial_indices_device,
                        fused.argmax_partial_capacity,
                        fused_completion_state_->counter_device,
                        bound_workspace_);
                    if (status == cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::FusedLaunched)
                    {
                        const int cuda_fused_scan =
                            (cuda_gemm->nativeCodebookId() == 8u)
                                ? std::min((params_.vocab_size + 127) / 128, fused.argmax_partial_capacity)
                                : 0;
                        if (!pack_top2_if_requested(cuda_fused_scan, /*indices_are_local=*/false))
                            return false;
                        gpuExecution().publish(pairs_output);
                        if (logits->gpu_data_ptr() && logits != pairs_output)
                            gpuExecution().publish(logits);
                        PerfStatsCollector::addCounter(
                            "lm_head",
                            "cuda_fused_shard_local_argmax",
                            1.0,
                            "gemm",
                            params_.device_id.to_string(),
                            {{"route", cuda_gemm->nativeCodebookId() == 19u ? "fused_q8_coalesced" : "fused_q6_coalesced"}});
                        return true;
                    }
                    if (status == cuda::CUDAQuantisedGemmKernel::FusedShardLocalArgmaxStatus::Error)
                    {
                        LOG_ERROR("[LMHeadStage] Fused CUDA Q6_K/Q8_0 LM-head + shard-local argmax failed");
                        return false;
                    }
                }
            }
#endif

            // Complete all-codebook general two-stage path (Q4/Q5/Q6/IQ/floating/bias/small-N/CUDA).
            bool gemm_ok = false;
#ifdef HAVE_CUDA
            auto *const fp_gemm_m1 = (params_.device_id.is_cuda() && params_.serial_equivalent_partition_width == 0)
                ? dynamic_cast<cuda::CUDAFloatingPointGemmKernel *>(lm_gemm)
                : nullptr;
            if (fp_gemm_m1 && fp_gemm_m1->canUseBF16ExactTCLMHead(
                    hidden_states, logits, lm_m, params_.vocab_size, params_.d_model, params_.bias_tensor, lm_activation_offset))
            {
                gemm_ok = fp_gemm_m1->multiply_bf16_exact_tc_lmhead(
                    hidden_states, logits, lm_m, params_.vocab_size, params_.d_model, lm_activation_offset);
            }
            else
#endif
            {
                gemm_ok = lm_gemm->multiply_tensor(
                    hidden_states,
                    logits,
                    lm_m,
                    params_.vocab_size,
                    params_.d_model,
                    true,
                    1.0f, 0.0f,
                    params_.bias_tensor,
                    params_.mpi_ctx,
                    params_.device_id.toKernelDeviceIndex(),
                    bound_workspace_,
                    lm_activation_offset);
            }
            if (!gemm_ok)
            {
                LOG_ERROR("[LMHeadStage] General LM-head GEMM failed before shard-local argmax");
                return false;
            }
            gpuExecution().publish(logits);
            gpuExecution().requirePreparedOutput(pairs_output);

            IBackend *backend = getBackendFor(params_.device_id);
            if (!backend || !logits->gpu_data_ptr() || !pairs_output->gpu_data_ptr())
            {
                LOG_ERROR("[LMHeadStage] Missing GPU backend or device storage for general shard-local argmax");
                return false;
            }
            if (!backend->enqueueArgmaxF32RowsShardLocalToPairsDevice(
                    logits->gpu_data_ptr(),
                    1,
                    params_.vocab_size,
                    fused.vocab_offset,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    pairs_output->gpu_data_ptr(),
                    fused.argmax_partial_values_device,
                    fused.argmax_partial_indices_device,
                    fused.argmax_partial_capacity,
                    params_.device_id.gpu_ordinal(),
                    stream))
            {
                LOG_ERROR("[LMHeadStage] General shard-local argmax launch failed");
                return false;
            }
            const int general_num_partials = std::min(
                std::max(1, (params_.vocab_size + 255) / 256),
                fused.argmax_partial_capacity);
            if (!pack_top2_if_requested(general_num_partials, /*indices_are_local=*/false))
                return false;
            gpuExecution().publish(pairs_output);
            PerfStatsCollector::addCounter(
                "lm_head",
                params_.device_id.is_cuda() ? "cuda_fused_shard_local_argmax" : "rocm_fused_shard_local_argmax",
                1.0,
                "gemm",
                params_.device_id.to_string(),
                {{"route", "general_two_stage"}});
            return true;
        }

        if (!params_.device_id.is_gpu() &&
            params_.cpu_shadow_screen.has_value() &&
            cpu::lm_head_shadow::isShadowModeUsingQ4Slab(params_.cpu_shadow_screen->mode) &&
            lm_m == 1)
        {
            if (!retained_cpu_state_ || !retained_cpu_state_->shadow_ready)
                prepareForRetainedTeam(ctx);
            if (retained_cpu_state_ && retained_cpu_state_->shadow_ready && retained_cpu_state_->kernel)
            {
                const auto &scfg = *params_.cpu_shadow_screen;
                cpu::lm_head_shadow::CPULMHeadShadowRequest sreq{};
                sreq.mode = static_cast<cpu::lm_head_shadow::CPULMHeadShadowMode>(scfg.mode);
                sreq.hidden = hidden_states->data() + static_cast<size_t>(lm_activation_offset) * static_cast<size_t>(params_.d_model);
                sreq.local_logits = logits->mutable_data();
                sreq.gathered_logits = retained_cpu_state_->gathered_base
                    ? retained_cpu_state_->gathered_base->mutable_data()
                    : nullptr;
                sreq.vocab_offset = scfg.vocab_offset;
                sreq.full_vocab = scfg.full_vocab;
                sreq.prefix_cols = scfg.prefix_cols;
                sreq.extra_shortlist_buf = retained_cpu_state_->draft_shortlist_ptr;
                sreq.extra_shortlist_max = retained_cpu_state_->draft_shortlist_max_extra;
                sreq.fallback_extra_cols = scfg.fallback_extra_cols;
                sreq.tp_ctx = scfg.tp_ctx;
                sreq.refine_top_k = scfg.refine_top_k;
                sreq.serial_partition_width = params_.serial_equivalent_partition_width;
                sreq.compact_result = retained_cpu_state_->compact_result_ptr;
                sreq.compact_producer_tag = scfg.compact_producer_tag;
                sreq.skip_dense_logits_write = scfg.skip_dense_logits_write;
                bool ok = true;
                OMP_LAYER_PARALLEL({
                    const bool res = retained_cpu_state_->shadow_engine.executeInTeam(
                        retained_cpu_state_->kernel->packedWeights(), sreq);
                    if (omp_get_thread_num() == 0)
                        ok = res;
                });
                return ok;
            }
        }

        // Clear any previous CPU shadow compact result before non-shadow execution (prefill,
        // stochastic, penalized, KLD, or verifier) so samplers never observe a stale token.
        cpu::lm_head_shadow::CPULMHeadShadowCompactResult *non_retained_compact_result = nullptr;
        if (!params_.device_id.is_gpu() && bound_workspace_ &&
            bound_workspace_->hasBuffer(cpu::lm_head_shadow::kLMHeadCPUShadowCompactResultBufferName) &&
            bound_workspace_->getBufferSize(cpu::lm_head_shadow::kLMHeadCPUShadowCompactResultBufferName) >=
                sizeof(cpu::lm_head_shadow::CPULMHeadShadowCompactResult))
        {
            non_retained_compact_result = static_cast<cpu::lm_head_shadow::CPULMHeadShadowCompactResult *>(
                bound_workspace_->getBuffer(cpu::lm_head_shadow::kLMHeadCPUShadowCompactResultBufferName));
            if (non_retained_compact_result)
            {
                non_retained_compact_result->magic = 0;
                non_retained_compact_result->producer_tag = 0;
            }
        }

        if (!params_.device_id.is_gpu() &&
            params_.cpu_verifier_compact_argmax.has_value() &&
            params_.cpu_verifier_compact_argmax->use_exact_certified_shadow &&
            params_.cpu_verifier_compact_argmax->pairs_output != nullptr &&
            lm_m >= 2 && lm_m <= cpu::lm_head_shadow::CPULMHeadShadowEngine::kMaxMultiRows)
        {
            if (!retained_cpu_state_ || !retained_cpu_state_->verifier_shadow_ready)
                prepareForRetainedTeam(ctx);
            if (retained_cpu_state_ && retained_cpu_state_->verifier_shadow_ready &&
                retained_cpu_state_->kernel && retained_cpu_state_->verifier_pairs_base)
            {
                auto original_rows = params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(lm_m));
                const int live_rows = original_rows.activeRowsFor(
                    original_rows.countOwner() ? *original_rows.countOwner() : original_rows.countCapacity());
                const auto &vcfg = *params_.cpu_verifier_compact_argmax;
                cpu::lm_head_shadow::CPULMHeadShadowMultiRowRequest mreq{};
                mreq.hidden = hidden_states->data();
                mreq.live_rows = live_rows;
                mreq.vocab_offset = vcfg.vocab_offset;
                mreq.full_vocab = vcfg.full_vocab;
                mreq.tp_ctx = vcfg.tp_ctx;
                mreq.pairs_output = retained_cpu_state_->verifier_pairs_base->mutable_data();
                bool ok = true;
                OMP_LAYER_PARALLEL({
                    const bool res = retained_cpu_state_->shadow_engine.executeMultiRowExactInTeam(
                        retained_cpu_state_->kernel->packedWeights(), mreq);
                    if (omp_get_thread_num() == 0)
                        ok = res;
                });
                if (ok)
                {
                    PerfStatsCollector::addCounter(
                        "mtp",
                        "lm_head_grouped_decode_equivalent_verifier_prefill_rows",
                        static_cast<double>(lm_m),
                        {},
                        params_.device_id.to_string(),
                        {{"route", "cpu_exact_shadow_multirow"}});
                }
                return ok;
            }
        }

        // Bias is passed directly to GEMM kernel for fused application.
        // CPU NativeQuantised uses its runtime-row grouped path here for verifier rows;
        // parity tests compare these rows against serial one-token decode.
        bool success = false;
        if (params_.force_decode_equivalent_verifier_prefill &&
            params_.compute_all_positions &&
            lm_m > 1)
        {
            success = executeDecodeEquivalentVerifierPrefill(
                hidden_states,
                logits,
                lm_gemm,
                lm_m);
        }
        else
        {
#ifdef HAVE_CUDA
            auto *const fp_gemm_ord = (params_.device_id.is_cuda() && params_.serial_equivalent_partition_width == 0)
                ? dynamic_cast<cuda::CUDAFloatingPointGemmKernel *>(lm_gemm)
                : nullptr;
            if (fp_gemm_ord && fp_gemm_ord->canUseBF16ExactTCLMHead(
                    hidden_states, logits, lm_m, params_.vocab_size, params_.d_model, params_.bias_tensor, lm_activation_offset))
            {
                success = fp_gemm_ord->multiply_bf16_exact_tc_lmhead(
                    hidden_states, logits, lm_m, params_.vocab_size, params_.d_model, lm_activation_offset);
            }
            else
#endif
            {
                success = lm_gemm->multiply_tensor(
                    hidden_states,
                    logits,
                    lm_m,
                    params_.vocab_size,
                    params_.d_model,
                    true, // transpose_B (lm_head is [vocab_size, d_model])
                    1.0f, 0.0f,
                    params_.bias_tensor, // Bias fused into GEMM
                    params_.mpi_ctx,
                    params_.device_id.toKernelDeviceIndex(),
                    bound_workspace_,
                    lm_activation_offset);
            }
        }

        if (!success)
        {
            LOG_ERROR("[LMHeadStage] GEMM failed");
            return false;
        }

        const bool want_verifier_compact =
            !params_.device_id.is_gpu() &&
            params_.cpu_verifier_compact_argmax.has_value() &&
            params_.cpu_verifier_compact_argmax->pairs_output != nullptr;
        const bool want_native_compact =
            !params_.device_id.is_gpu() &&
            !want_verifier_compact &&
            lm_m == 1 &&
            params_.cpu_shadow_screen.has_value() &&
            params_.cpu_shadow_screen->mode ==
                static_cast<std::uint8_t>(cpu::lm_head_shadow::CPULMHeadShadowMode::NativeCompactArgmax);
        if (want_verifier_compact || want_native_compact)
        {
            if (!retained_cpu_state_)
                retained_cpu_state_ = std::make_unique<RetainedCPUSingleRowState>();
            float *pairs_out = nullptr;
            int live_rows = 1;
            int vocab_offset = 0;
            ITPContext *tp_ctx = nullptr;
            if (want_verifier_compact)
            {
                auto *pairs_base = requireTensorBasePtr(params_.cpu_verifier_compact_argmax->pairs_output, "pairs_output");
                if (!pairs_base)
                    return false;
                auto original_rows = params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(lm_m));
                live_rows = original_rows.activeRowsFor(
                    original_rows.countOwner() ? *original_rows.countOwner() : original_rows.countCapacity());
                vocab_offset = params_.cpu_verifier_compact_argmax->vocab_offset;
                tp_ctx = params_.cpu_verifier_compact_argmax->tp_ctx;
                pairs_out = pairs_base->mutable_data();
            }
            else
            {
                vocab_offset = params_.cpu_shadow_screen->vocab_offset;
                tp_ctx = params_.cpu_shadow_screen->tp_ctx;
                pairs_out = retained_cpu_state_->native_compact_pair.data();
            }
            bool ok = true;
            OMP_LAYER_PARALLEL({
                const bool res = cpu::lm_head_shadow::executeCPUVerifierCompactArgmaxInTeam(
                    logits->data(), live_rows, params_.vocab_size, vocab_offset,
                    tp_ctx, pairs_out, retained_cpu_state_->verifier_argmax_scratch);
                if (omp_get_thread_num() == 0)
                    ok = res;
            });
            if (ok && want_native_compact && non_retained_compact_result)
            {
                const auto &scfg = *params_.cpu_shadow_screen;
                non_retained_compact_result->magic =
                    cpu::lm_head_shadow::CPULMHeadShadowCompactResult::kValidMagic;
                non_retained_compact_result->producer_tag = scfg.compact_producer_tag;
                non_retained_compact_result->local_count = 0;
                non_retained_compact_result->local_vocab_limit = params_.vocab_size;
                non_retained_compact_result->gathered_count = 0;
                non_retained_compact_result->gathered_vocab_limit = scfg.full_vocab;
                non_retained_compact_result->global_top1_val = retained_cpu_state_->native_compact_pair[0];
                non_retained_compact_result->global_top1_id = std::bit_cast<std::int32_t>(
                    retained_cpu_state_->native_compact_pair[1]);
                non_retained_compact_result->global_top2_val = -std::numeric_limits<float>::infinity();
            }
            return ok;
        }

        if (params_.device_id.is_gpu())
            gpuExecution().publish(logits);

        return true;
    }

    bool LMHeadStage::executeDecodeEquivalentVerifierPrefill(
        const TensorBase *hidden_states,
        TensorBase *logits,
        ITensorGemm *lm_gemm,
        int lm_m)
    {
        if (!hidden_states || !logits || !lm_gemm)
            return false;
        const bool is_gpu = params_.device_id.is_gpu();
        void *stream = gpuStream();
        if (is_gpu && !stream)
        {
            LOG_ERROR("[LMHeadStage] Grouped verifier GPU LM-head requires an explicit stream");
            return false;
        }

        if (hidden_states->native_type() != TensorType::FP32 ||
            logits->native_type() != TensorType::FP32)
        {
            LOG_ERROR("[LMHeadStage] Decode-equivalent verifier LM-head requires FP32 hidden/logits"
                      << " hidden=" << hidden_states->dtype_name()
                      << " logits=" << logits->dtype_name());
            return false;
        }

        std::vector<ITensorGemm::TensorProjectionDesc> projections = {
            {lm_gemm, logits, params_.vocab_size, params_.bias_tensor, "lm_head"}};
        auto original_rows = params_.verifier_row_range;
        const bool materialized = params_.compute_all_positions &&
            !params_.use_prefill_replay_row_offset && !original_rows;
        // Selection writes every compact destination, including clamped indices.
        // Inheriting the source request's count here would change that row domain.
        if (materialized) original_rows = DeviceRowRange::fullyActive(lm_m);
        auto verifier_rows = lm_gemm->beginVerifierDecodeEquivalentScope(original_rows);
#ifdef HAVE_CUDA
        if (is_gpu && params_.device_id.is_cuda() && params_.serial_equivalent_partition_width == 0)
        {
            if (auto *fp_gemm = dynamic_cast<cuda::CUDAFloatingPointGemmKernel *>(lm_gemm);
                fp_gemm && fp_gemm->canUseBF16ExactTCLMHead(
                    hidden_states, logits, lm_m, params_.vocab_size, params_.d_model, params_.bias_tensor))
            {
                const DeviceRowRange *const prefix_rows = ITensorGemm::VerifierKernelModeScope::prefixForFloating(lm_m);
                const DeviceRequestRowRanges *const req_rows = ITensorGemm::VerifierKernelModeScope::requestsFor(lm_m);
                if (!fp_gemm->multiply_bf16_exact_tc_lmhead(
                        hidden_states, logits, lm_m, params_.vocab_size, params_.d_model, 0, prefix_rows, req_rows))
                {
                    LOG_ERROR("[LMHeadStage] Batch-invariant 3-limb BF16 TC LM-head failed");
                    return false;
                }
                gpuExecution().publish(logits);
                PerfStatsCollector::addCounter(
                    "mtp",
                    "lm_head_grouped_decode_equivalent_verifier_prefill_rows",
                    static_cast<double>(lm_m),
                    {},
                    params_.device_id.to_string(),
                    {{"route", "cuda_bf16_3limb_tc"}});
                return true;
            }
        }
#endif
        if (!is_gpu && lm_m >= 2 && original_rows.has_value())
        {
            if (auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(lm_gemm))
            {
                const int live_rows = original_rows->activeRowsFor(
                    original_rows->countOwner() ? *original_rows->countOwner() : original_rows->countCapacity());
                if (live_rows >= 2 &&
                    native_kernel->multiply_lm_head_verifier_rows_cpu(
                        hidden_states, logits, lm_m, live_rows,
                        params_.vocab_size, params_.d_model, params_.bias_tensor,
                        params_.serial_equivalent_partition_width, bound_workspace_))
                {
                    PerfStatsCollector::addCounter(
                        "mtp",
                        "lm_head_grouped_decode_equivalent_verifier_prefill_rows",
                        static_cast<double>(lm_m),
                        {},
                        params_.device_id.to_string(),
                        {{"route", "grouped_cpu_multirow"}});
                    return true;
                }
            }
        }
        std::optional<VerifierProjectionBundleBinding> operation;
        if (materialized && params_.serial_equivalent_partition_width == 0)
            operation = VerifierProjectionBundleBinding::bind(
                VerifierProjectionBundleKind::MaterializedLMHead, params_.device_id,
                hidden_states, *original_rows, params_.d_model, projections);
        // Unmeasured heads hide any enclosing operation; they cannot acquire a
        // parent's fused-source identity by becoming a singleton backend call.
        const ScopedVerifierProjectionBundle original_operation(std::move(operation));
        const bool success = lm_gemm->multiply_fused_verifier_rows_decode_equivalent(
            hidden_states,
            projections,
            lm_m,
            params_.d_model,
            params_.mpi_ctx,
            bound_workspace_);
        if (!success)
        {
            LOG_ERROR("[LMHeadStage] Grouped decode-equivalent LM-head failed"
                      << " device=" << params_.device_id.to_string()
                      << " m=" << lm_m
                      << " vocab=" << params_.vocab_size
                      << " d_model=" << params_.d_model);
            return false;
        }

        if (is_gpu)
            gpuExecution().publish(logits);
        PerfStatsCollector::addCounter(
            "mtp",
            "lm_head_grouped_decode_equivalent_verifier_prefill_rows",
            static_cast<double>(lm_m),
            {},
            params_.device_id.to_string(),
            {{"route", "grouped"}});
        return true;
    }

    size_t LMHeadStage::estimatedFlops() const
    {
        const int effective_m = params_.compute_all_positions
                                    ? params_.seq_len
                                    : ((params_.seq_len > 1) ? 1 : params_.seq_len);
        // GEMM: 2 * m * vocab_size * d_model
        return 2ULL * effective_m * params_.vocab_size * params_.d_model;
    }

    size_t LMHeadStage::estimatedMemoryBytes() const
    {
        const int effective_m = params_.compute_all_positions
                                    ? params_.seq_len
                                    : ((params_.seq_len > 1) ? 1 : params_.seq_len);
        // Read: hidden [m, d_model], lm_head [vocab_size, d_model]
        // Write: logits [m, vocab_size]
        const size_t hidden_bytes = static_cast<size_t>(effective_m) * params_.d_model * sizeof(float);
        const size_t weight_bytes = estimatedWeightMatrixBytes(
            params_.lm_head_weight,
            static_cast<size_t>(params_.vocab_size),
            static_cast<size_t>(params_.d_model));
        const size_t output_bytes = static_cast<size_t>(effective_m) * params_.vocab_size * sizeof(float);
        return hidden_bytes + weight_bytes + output_bytes;
    }

    bool LMHeadStage::supportsBackend(ComputeBackendType backend) const
    {
        // LM head uses KernelFactory which supports CPU and GPU
        switch (backend)
        {
        case ComputeBackendType::CPU:
        case ComputeBackendType::GPU_CUDA:
        case ComputeBackendType::GPU_ROCM:
            return true;
        default:
            return false;
        }
    }

    StageDumpInfo LMHeadStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;

        if (params_.hidden_states)
        {
            info.addInput("hidden_states", params_.hidden_states,
                          params_.seq_len, params_.d_model);
        }

        if (params_.lm_head_weight)
        {
            info.addWeight("lm_head_weight", params_.lm_head_weight);
        }

        if (params_.logits)
        {
            const int effective_m = params_.compute_all_positions
                                        ? params_.seq_len
                                        : ((params_.seq_len > 1) ? 1 : params_.seq_len);
            info.addOutput("logits", params_.logits,
                           effective_m, params_.vocab_size);
        }

        info.addScalarInt("seq_len", params_.seq_len);
        info.addScalarInt("d_model", params_.d_model);
        info.addScalarInt("vocab_size", params_.vocab_size);
        info.addScalarBool("compute_all_positions", params_.compute_all_positions);
        info.addScalarBool("has_bias", params_.bias_tensor != nullptr);
        info.addScalarBool("fused_shard_local_argmax", params_.fused_shard_local_argmax.has_value());
        info.addScalarInt("shadow_phase",
            params_.fused_shard_local_argmax.has_value()
                ? static_cast<int>(params_.fused_shard_local_argmax->shadow_phase)
                : 0);
        info.addScalarInt("device_id", params_.device_id.toKernelDeviceIndex());

        return info;
    }

    StageBufferRequirements LMHeadStage::getBufferRequirements() const
    {
        StageBufferRequirements reqs;

        if (!params_.hidden_states || !params_.lm_head_weight || !params_.logits)
            return reqs; // Empty if tensors not set

        // INPUT buffer (hidden states)
        BufferTensorType hidden_type = toBufferTensorType(params_.hidden_states->native_type());
        reqs.addInput("hidden_states",
                      {static_cast<size_t>(params_.seq_len), static_cast<size_t>(params_.d_model)},
                      hidden_type);

        // WEIGHT buffer (LM head weights - may be quantized)
        BufferTensorType weight_type = toBufferTensorType(params_.lm_head_weight->native_type());
        reqs.addWeight("lm_head_weight",
                       {static_cast<size_t>(params_.vocab_size), static_cast<size_t>(params_.d_model)},
                       weight_type);

        // OUTPUT buffer (logits)
        BufferTensorType logits_type = toBufferTensorType(params_.logits->native_type());
        reqs.addOutput("logits",
                       {static_cast<size_t>(params_.seq_len), static_cast<size_t>(params_.vocab_size)},
                       logits_type);

        // Optional bias tensor
        if (params_.bias_tensor)
        {
            BufferTensorType bias_type = toBufferTensorType(params_.bias_tensor->native_type());
            reqs.addWeight("bias", {static_cast<size_t>(params_.vocab_size)}, bias_type);
        }

        return reqs;
    }

    // =============================================================================
    // IWorkspaceConsumerStage Implementation
    // =============================================================================

    std::unique_ptr<ITensorGemm::OutputPartitionEquivalenceScope>
    LMHeadStage::beginOutputPartitionScope(ITensorGemm *kernel) const
    {
        if (params_.serial_equivalent_partition_width <= 0) return {};
        if (!kernel || params_.serial_equivalent_partition_width > params_.vocab_size)
            throw std::logic_error("[LMHeadStage] Invalid prepared mirrored-output partition contract");
        return kernel->beginOutputPartitionEquivalenceScope(
            params_.vocab_size, params_.serial_equivalent_partition_width);
    }

    WorkspaceRequirements LMHeadStage::getWorkspaceRequirements(int m, int n, int k) const
    {
        // A mirrored head writes every vocabulary column but retains its
        // serial TP shard's reduction tree. Pricing with full-N policy could
        // declare zero partials and then require them during execution.
        const auto partition_scope = beginOutputPartitionScope(
            const_cast<LMHeadStage *>(this)->resolvePreparedKernel("LMHeadStage::getWorkspaceRequirements"));
        WorkspaceRequirements reqs = IWorkspaceConsumerStage::getWorkspaceRequirements(m, n, k);

        const auto *logits = dynamic_cast<const TensorBase *>(params_.logits);
        if (params_.device_id.is_rocm() && logits && logits->isMapped())
        {
            const int effective_m = params_.compute_all_positions
                                        ? params_.seq_len
                                        : ((params_.seq_len > 1) ? 1 : params_.seq_len);
            if (effective_m > 0 && params_.vocab_size > 0)
            {
                const size_t bytes = static_cast<size_t>(effective_m) *
                                     static_cast<size_t>(params_.vocab_size) *
                                     sizeof(float);
                reqs.buffers.push_back({
                    GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT,
                    bytes,
                    256,
                    true});
            }
        }
        if (params_.device_id.is_cuda() && logits)
            cuda::floating_gemm_workspace::requireAdmittedProjectionOutput(logits->isMapped());

        // Always declare the 4-byte self-resetting completion counter on ROCm LMHead stages
        // so WorkspaceDeclaration preflight (which builds the MTP graph before live argmax
        // partial pointers are bound) and live fused-argmax capture publish identical
        // SerialGraphFamily workspace schemas.
        if (params_.device_id.is_rocm() || params_.device_id.is_cuda())
        {
            reqs.buffers.emplace_back(
                GemmWorkspaceBuffers::ROCM_LM_HEAD_ARGMAX_COMPLETION,
                sizeof(std::uint32_t),
                256,
                true,
                WorkspaceExecutionRegime::Any,
                WorkspaceContentLifetime::SerialGraphFamily);

            if (isPreparedWeightEligibleForShadowScreen(
                    params_.lm_head_shadow_screen_policy,
                    params_.prepared_store,
                    params_.prepared_ref,
                    params_.serial_equivalent_partition_width,
                    params_.bias_tensor) &&
                params_.vocab_size >= kLMHeadShadowMinVocabShard)
            {
                const auto ws_bytes = computeLMHeadShadowWorkspaceBytes(params_.vocab_size);
                reqs.buffers.emplace_back(
                    GemmWorkspaceBuffers::LM_HEAD_SHADOW_UB,
                    ws_bytes.ub_bytes,
                    256,
                    true,
                    WorkspaceExecutionRegime::Any,
                    WorkspaceContentLifetime::SerialGraphFamily);
                reqs.buffers.emplace_back(
                    GemmWorkspaceBuffers::LM_HEAD_SHADOW_SURVIVOR_IDS,
                    ws_bytes.survivor_ids_bytes,
                    256,
                    true,
                    WorkspaceExecutionRegime::Any,
                    WorkspaceContentLifetime::SerialGraphFamily);
                reqs.buffers.emplace_back(
                    GemmWorkspaceBuffers::LM_HEAD_SHADOW_CONTROL,
                    ws_bytes.control_bytes,
                    256,
                    true,
                    WorkspaceExecutionRegime::Any,
                    WorkspaceContentLifetime::SerialGraphFamily);
                reqs.buffers.emplace_back(
                    kLMHeadDraftShortlistBufferName,
                    ws_bytes.draft_shortlist_bytes,
                    256,
                    true,
                    WorkspaceExecutionRegime::Any,
                    WorkspaceContentLifetime::SerialGraphFamily);
            }
        }
        else if (!params_.device_id.is_gpu())
        {
            const auto &screen = params_.cpu_shadow_screen;
            const bool screened = screen.has_value() && screen->mode != 0;
            reqs.merge(cpu::lm_head_shadow::terminalWorkspaceRequirements(params_.vocab_size, screened,
                screened && screen->mode == static_cast<std::uint8_t>(cpu::lm_head_shadow::CPULMHeadShadowMode::ShortlistQ4Shadow)));
        }

        return reqs;
    }

    IWorkspaceConsumer *LMHeadStage::getKernelAsWorkspaceConsumer()
    {
        // Get the GEMM kernel and return it as workspace consumer
        // The kernel needs workspace for its ACC_INT32 accumulator buffer
        // (vocab_size × M × sizeof(int32_t) can be large, but DeviceGraphOrchestrator
        // now dynamically sizes the budget based on max_seq_len × vocab_size)
        auto *lm_head_weight = requireTensorBasePtr(params_.lm_head_weight, "lm_head_weight");
        if (!lm_head_weight)
        {
            LOG_DEBUG("[LMHeadStage::getKernelAsWorkspaceConsumer] No weight tensor available");
            return nullptr;
        }

        ITensorGemm *lm_gemm = resolvePreparedKernel("LMHeadStage::getKernelAsWorkspaceConsumer");
        if (!lm_gemm)
        {
            LOG_DEBUG("[LMHeadStage::getKernelAsWorkspaceConsumer] No GEMM kernel available");
            return nullptr;
        }

        auto *consumer = dynamic_cast<IWorkspaceConsumer *>(lm_gemm);
        LOG_TRACE("[LMHeadStage::getKernelAsWorkspaceConsumer] Returning kernel=" << (void *)lm_gemm
                                                                                  << " as consumer=" << (void *)consumer);
        return consumer;
    }

    StageBufferContract LMHeadStage::bufferContract() const
    {
        if (!params_.input_buffer_id || !params_.output_buffer_id)
            return {};

        auto contract = StageBufferContract::build()
                            .addInput(*params_.input_buffer_id)
                            .addOutput(*params_.output_buffer_id);
        if (params_.fused_shard_local_argmax.has_value())
        {
            if (params_.fused_shard_local_argmax->shadow_phase == ShadowScreenPhase::CompactAndRefine)
                contract.addInput(params_.fused_shard_local_argmax->pairs_output_buffer_id);
            if (params_.fused_shard_local_argmax->pairs_output_buffer_id != *params_.output_buffer_id)
                contract.addOutput(params_.fused_shard_local_argmax->pairs_output_buffer_id);
            contract.addOutput(BufferId::ARGMAX_PARTIAL_VALS);
            contract.addOutput(BufferId::ARGMAX_PARTIAL_IDXS);
        }
        if (params_.cpu_shadow_screen.has_value() &&
            params_.cpu_shadow_screen->gathered_logits != nullptr &&
            params_.cpu_shadow_screen->gathered_logits_buffer_id != *params_.output_buffer_id)
        {
            contract.addOutput(params_.cpu_shadow_screen->gathered_logits_buffer_id);
        }
        if (params_.cpu_verifier_compact_argmax.has_value() &&
            params_.cpu_verifier_compact_argmax->pairs_output != nullptr &&
            params_.cpu_verifier_compact_argmax->pairs_output_buffer_id != *params_.output_buffer_id)
        {
            contract.addOutput(params_.cpu_verifier_compact_argmax->pairs_output_buffer_id);
        }
        // The projection consumes its store-owned prepared representation.
        if (params_.lm_head_weight)
        {
            contract.addPreparedWeight(
                const_cast<ITensor *>(params_.lm_head_weight),
                params_.prepared_store,
                params_.prepared_ref.value_or(PreparedWeightRef{}));
        }
        if (params_.bias_tensor)
            contract.addWeight(const_cast<ITensor *>(static_cast<const ITensor *>(params_.bias_tensor)));
        return contract;
    }

} // namespace llaminar2
