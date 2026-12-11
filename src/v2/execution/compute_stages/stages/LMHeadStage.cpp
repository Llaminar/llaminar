/** @file LMHeadStage.cpp
 * @brief Original LM-head execution, row materialization and serial arithmetic ownership.
 * Identity layouts borrow their explicit device counts. Compact all-position
 * inputs are already fully written and bind fixed rows, independent of enclosing
 * verifier prefixes. Original operation scopes retain input/prepared/output
 * identity before backend subgrouping; no live count is read on the host.
 */

#include "LMHeadStage.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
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

namespace llaminar2
{

    // =============================================================================
    // LMHeadStage Implementation
    // =============================================================================

    LMHeadStage::LMHeadStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
    }

    struct LMHeadStage::RetainedCPUSingleRowState
    {
        const cpu::native_quantised::CPUNativeQuantisedGemmKernel *kernel = nullptr;
        cpu::native_quantised::CPUNativeQuantisedGemmKernel::RetainedSingleRowBinding binding{};
        bool ready = false;
    };

    LMHeadStage::~LMHeadStage() = default;

    IComputeStage::CPURetainedTeamMode LMHeadStage::cpuRetainedTeamMode() const noexcept
    {
        const bool static_single_verifier_row =
            !params_.verifier_row_range.has_value() ||
            (params_.verifier_row_range->physicalRows() == 1 &&
             params_.verifier_row_range->capacity() == 1 &&
             params_.verifier_row_range->countOwner() == nullptr);
        if (params_.device_id.is_gpu() || params_.seq_len != 1 ||
            params_.compute_all_positions ||
            !static_single_verifier_row ||
            params_.bias_tensor != nullptr ||
            params_.effective_last_row_idx > 0 ||
            !params_.hidden_states || !params_.lm_head_weight || !params_.logits ||
            params_.hidden_states->native_type() != TensorType::FP32 ||
            params_.logits->native_type() != TensorType::FP32 ||
            !params_.prepared_store || !params_.prepared_ref.has_value() ||
            !bound_workspace_)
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

        ITensorGemm *lm_gemm = resolvePreparedKernel("LMHeadStage");
        auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(lm_gemm);
        if (!native_kernel)
            return;
        const auto *hidden_base = dynamic_cast<const TensorBase *>(params_.hidden_states);
        auto *logits_base = dynamic_cast<TensorBase *>(params_.logits);
        if (!native_kernel->prepareSingleRowRetainedBinding(
                hidden_base, logits_base, nullptr,
                params_.vocab_size, params_.d_model,
                /*two_term=*/false, bound_workspace_,
                retained_cpu_state_->binding,
                params_.serial_equivalent_partition_width))
        {
            return;
        }
        retained_cpu_state_->kernel = native_kernel;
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
            retained_cpu_state_->kernel->executeSingleRowInTeam(retained_cpu_state_->binding);
            return true;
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

        if (!success)
        {
            LOG_ERROR("[LMHeadStage] GEMM failed");
            return false;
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
        size_t hidden_bytes = effective_m * params_.d_model * sizeof(float);
        size_t weight_bytes = params_.vocab_size * params_.d_model * sizeof(float); // Approximation for quantized
        size_t output_bytes = effective_m * params_.vocab_size * sizeof(float);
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
        // A genuinely host-mapped CUDA logits tensor is priced at its exact
        // extent here; the floating-GEMM kernel no longer reserves a blanket
        // 8 x M x N redirect and fails loudly when a mapped output lacks this
        // declaration.
        if (params_.device_id.is_cuda() && logits && logits->isMapped())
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
                    GemmWorkspaceBuffers::CUDA_FP32_MAPPED_REDIRECT,
                    bytes,
                    256,
                    true});
            }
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
