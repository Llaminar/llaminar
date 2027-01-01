/**
 * @file GEMMStage.cpp
 * @brief Prepared participant-local projections with ordered output publication.
 *
 * Causal query work borrows original frontier/live publications and remains
 * independent of arithmetic. Only cold setup may publish an address-only table.
 * Verifier scopes borrow device counts; adapters retain physical scratch and
 * exact stream ordering. Fused SwiGLU consumes two [M,K] operands before the
 * projection produces [M,N]. Diagnostic descriptors preserve those distinct
 * dimensions so a stage dump cannot truncate or overread the gate operand.
 * Typed bias remains the same source tensor through ordinary and verifier
 * dispatch; unsupported typed fused bias declarations fail before submission.
 * HC two-term input publication retains the original activated FP32 value,
 * backend nonlinear arithmetic and prepared projection/workspace authority.
 * GDN-output residual counters observe successful host submission using the
 * same immutable prepared binding, never device live rows or replay completion.
 */

#include "GEMMStage.h"
#include "StageWeightBytesEstimate.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "kernels/cpu/gemm/FloatingPointGemmKernel.h"
#ifdef HAVE_ROCM
#include "kernels/rocm/gemm/ROCmQuantisedGemmKernel.h"
#endif
#ifdef HAVE_CUDA
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"
#endif
#include "kernels/common/HCDownOutputPublication.h"
#include "kernels/common/HCBranchNormSingleQ8Publication.h"
#include "kernels/common/HCDownProjectionInput.h"
#include <bit>
#include "kernels/common/FloatingProjectionRows.h"
#include "kernels/common/PrefillMInvariantScope.h"
#include "kernels/common/GPUQ8ResidualNative.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "../ComputeStageUtils.h"
#include "../../../utils/DebugEnv.h"
#include "../../../tensors/Tensors.h"
#include "../../../transfer/TransferEngine.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../../loaders/PreparedWeightStore.h"

#include "utils/OpenMPUtils.h"
#include "models/qwen4exp/Qwen4ExpHCUpArithmetic.h"
#include "models/qwen4exp/Qwen4ExpProjectionWorkspace.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <iomanip>

namespace llaminar2
{
    namespace
    {
        // Standalone GEMMStage executes a single matrix projection and never
        // invokes multi-stream executeFused(), so extra concurrent prefill
        // accumulator/kpart slots reserved for fused bundles are unused here.
        void trimUnusedConcurrentPrefillSlots(WorkspaceRequirements &requirements, int rows)
        {
            std::erase_if(requirements.buffers, [](const WorkspaceDescriptor &desc) {
                return desc.name == GemmWorkspaceBuffers::CUDA_CONCURRENT_PREFILL_ACC_INT32;
            });
            if (rows > 16 && debugEnv().gemm.cuda_concurrent_prefill)
            {
                for (auto &desc : requirements.buffers)
                {
                    if (desc.name == GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS &&
                        desc.size_bytes >= 4u && (desc.size_bytes % 4u) == 0u)
                    {
                        desc.size_bytes /= 4u;
                    }
                }
            }
        }
    } // namespace

    WorkspaceRequirements GEMMStage::getWorkspaceRequirements(int m, int n, int k) const
    {
        const int rows = std::max({1, m, params_.m});
        if(params_.quantized_operand_precision==QuantizedActivationOperandPrecision::TwoTermQ8) {
            auto *kernel=const_cast<GEMMStage*>(this)->getKernelAsWorkspaceConsumer();
            auto *gemm=dynamic_cast<ITensorGemm*>(kernel);
            if(!gemm)throw std::logic_error("Two-term Q8 requires an actual prepared tensor GEMM");
            const int columns=params_.output_range.empty()?params_.n:static_cast<int>(params_.output_range.size());
            auto requirements = gemm->q8ResidualCorrectionWorkspaceRequirements(rows,columns,params_.k);
            trimUnusedConcurrentPrefillSlots(requirements, rows);
            return requirements;
        }
        WorkspaceRequirements requirements;
#ifdef HAVE_CUDA
        if (auto *consumer = const_cast<GEMMStage *>(this)->getKernelAsWorkspaceConsumer())
        {
            if (const auto *cuda_gemm = dynamic_cast<const cuda::CUDAQuantisedGemmKernel *>(consumer))
            {
                requirements = cuda_gemm->getSingleProjectionWorkspaceRequirements(rows, n, k);
            }
            else
            {
                requirements = IWorkspaceConsumerStage::getWorkspaceRequirements(rows, n, k);
                trimUnusedConcurrentPrefillSlots(requirements, rows);
            }
        }
        else
        {
            requirements = IWorkspaceConsumerStage::getWorkspaceRequirements(rows, n, k);
            trimUnusedConcurrentPrefillSlots(requirements, rows);
        }
#else
        requirements = IWorkspaceConsumerStage::getWorkspaceRequirements(rows, n, k);
        trimUnusedConcurrentPrefillSlots(requirements, rows);
#endif
        // Execution selects the transform from the gate operand. The legacy
        // diagnostic flag is not an independent source of operation intent.
        if (params_.gate_input)
            if (auto *consumer = const_cast<GEMMStage *>(this)->getKernelAsWorkspaceConsumer())
                consumer->appendSwiGLUWorkspaceRequirements(
                    requirements, rows, params_.k > 0 ? params_.k : k);
        if (params_.beta != 0.0f)
            if (auto *consumer = const_cast<GEMMStage *>(this)->getKernelAsWorkspaceConsumer())
                consumer->appendOutputAccumulationWorkspaceRequirements(
                    requirements, rows, params_.n > 0 ? params_.n : n);
        if(projection_row_work_)projection_row_work_->appendWorkspaceRequirements(requirements);
        return requirements;
    }

    namespace
    {
        bool validateMatrixExtent(
            const TensorBase *tensor,
            const char *tensor_name,
            int required_rows,
            int required_cols)
        {
            if (!tensor)
            {
                LOG_ERROR("[GEMMStage] " << tensor_name << " is not a TensorBase");
                return false;
            }

            const auto &shape = tensor->shape();
            const size_t rows = shape.empty() ? 0 : shape[0];
            const size_t cols = shape.size() < 2 ? 1 : shape[1];
            if (rows < static_cast<size_t>(required_rows) ||
                cols < static_cast<size_t>(required_cols))
            {
                LOG_ERROR("[GEMMStage] Tensor extent mismatch for " << tensor_name
                                                                    << ": required >= ["
                                                                    << required_rows << ", " << required_cols
                                                                    << "], actual=[" << rows << ", " << cols << "]");
                return false;
            }
            return true;
        }

        /** @brief Accept a dense root by element count when its declared rows group several output rows. */
        bool validateDenseCapacity(const TensorBase *tensor, const char *tensor_name, int required_rows, int required_cols)
        {
            const auto required = static_cast<size_t>(required_rows) * static_cast<size_t>(required_cols);
            if (tensor && tensor->numel() >= required)
                return true;
            LOG_ERROR("[GEMMStage] Dense root " << tensor_name << " holds " << (tensor ? tensor->numel() : 0)
                                                << " elements, required " << required);
            return false;
        }

        ITensorGemm *resolvePreparedGemmForStage(
            const char *caller,
            const GEMMStage::Params &params,
            bool is_sliced)
        {
            if (!params.prepared_store || !params.prepared_ref.has_value())
            {
                LOG_ERROR("[" << caller << "] PreparedWeightStore and PreparedWeightRef are required for model GEMM resolution");
                return nullptr;
            }

            ITensorGemm *gemm = nullptr;
            if (is_sliced)
            {
                gemm = params.prepared_store->slicedGemmKernel(
                    params.prepared_ref.value(),
                    params.output_range.start,
                    params.output_range.end);
            }
            else
            {
                gemm = params.prepared_store->gemmKernel(params.prepared_ref.value());
            }

            if (!gemm)
            {
                LOG_ERROR("[" << caller << "] PreparedWeightRef was provided but no GEMM kernel was found in PreparedWeightStore");
            }
            return gemm;
        }

        /** @brief Resolve the sole typed bias authority without reading its value.
         * @param params Frozen typed projection operands.
         * @param columns Actual local output width consumed by this projection.
         * @return Original FP32 tensor/view, or null when no bias is declared.
         * @throws std::invalid_argument For typed fused-SwiGLU or malformed bias.
         */
        const TensorBase* typedProjectionBias(const GEMMStage::Params& params,int columns)
        {
            const auto* bias=params.bias_tensor?requireTensorBase(params.bias_tensor,"projection bias"):nullptr;
            if(params.bias_required&&!bias&&!params.bias)
                throw std::invalid_argument("GEMMStage requires its declared typed bias tensor");
            if(bias&&(params.gate_input||params.do_swiglu))
                throw std::invalid_argument("GEMMStage fused SwiGLU API cannot represent an added bias");
            if(bias&&(columns<=0||bias->native_type()!=TensorType::FP32||bias->numel()<static_cast<size_t>(columns)))
                throw std::invalid_argument("GEMMStage bias_tensor requires the actual local FP32 output width");
            return bias;
        }

        /**
         * @brief Infer the transpose flag expected by floating-point GEMM adapters.
         *
         * Quantized kernels in Llaminar own the `[N,K]` weight layout internally,
         * so graph builders pass `transpose_B=false` for ordinary model
         * projections.  The cuBLAS/hipBLAS floating-point adapters expose the
         * lower-level BLAS convention: a row-major model weight stored as
         * `[N,K]` must be consumed with `transpose_B=true` to compute
         * `C[M,N] = A[M,K] * W[N,K]^T`.
         *
         * MTP grouped verifier publication does not carry an explicit transpose
         * flag; the floating adapters' grouped hooks already use the `[N,K]`
         * model-weight convention.  Serial M=1 decode must therefore make the
         * same inference or byte-equivalence tests compare different matrix
         * products.  If a caller truly provides a floating weight stored as
         * `[K,N]`, its shape will not match `[n,k]` and the explicit
         * `params.transpose_B=false` setting is preserved.
         */
        bool effectiveTransposeBForWeight(
            const TensorBase *weight,
            int n,
            int k,
            bool requested_transpose)
        {
            if (requested_transpose || !weight)
                return requested_transpose;

            const TensorType type = weight->native_type();
            const bool floating_weight =
                type == TensorType::FP32 ||
                type == TensorType::FP16 ||
                type == TensorType::BF16;
            if (!floating_weight)
                return requested_transpose;

            const auto &shape = weight->shape();
            if (shape.size() >= 2 &&
                shape[0] == static_cast<size_t>(n) &&
                shape[1] == static_cast<size_t>(k))
            {
                return true;
            }
            return requested_transpose;
        }

    }

    // =============================================================================
    // GEMMStage::Params Implementation
    // =============================================================================

    const float *GEMMStage::Params::getBiasData() const
    {
        // Prefer bias_tensor over raw bias pointer for TensorSlice compatibility
        if (bias_tensor)
        {
            // Cast to TensorBase to access is_fp32_backed()
            auto *bias_base = dynamic_cast<const TensorBase *>(bias_tensor);
            if (!bias_base)
            {
                LOG_WARN("[GEMMStage::Params] bias_tensor is not TensorBase, ignoring.");
                return nullptr;
            }
            // Use unified data access interface - works for FP32Tensor and TensorSlice
            if (bias_base->is_fp32_backed())
            {
                return bias_base->data();
            }
            else
            {
                // Non-FP32-backed bias tensor (e.g., quantized) - not supported
                LOG_WARN("[GEMMStage::Params] bias_tensor is not FP32-backed, ignoring. "
                         "Type: "
                         << bias_base->dtype_name());
                return nullptr;
            }
        }
        // Fall back to raw bias pointer (legacy interface)
        return bias;
    }

    void GEMMStage::Params::validate(const std::string &stage_name) const
    {
        std::ostringstream errors;

        // Check required tensors
        if (!A)
        {
            errors << "Input tensor A is null. ";
        }
        if (!B)
        {
            errors << "Weight tensor B is null. ";
        }
        if (!C)
        {
            errors << "Output tensor C is null. ";
        }

        // Check dimensions
        if (m <= 0 || n <= 0 || k <= 0)
        {
            errors << "Invalid dimensions (m=" << m << ", n=" << n << ", k=" << k << "). ";
        }

        if(request_rows && (!force_decode_equivalent_verifier_prefill || verifier_row_range || request_rows->physicalRows()!=m ||
            gate_input || do_swiglu || bias || bias_tensor || bias_required || !output_range.empty() || alpha!=1.0f || beta!=0.0f))
            errors << "Counted floating requests require explicit decode-equivalent arithmetic, exact rows, no prefix/bias/fusion, alpha1 beta0. ";

        // Typed ordinary-prefill arithmetic policy: only a plain CUDA FP32 NxK
        // transpose-B projection with alpha=1/beta=0, M>1, no epilogue, may
        // request M-invariant fixed-order FP32 arithmetic. This is a typed
        // operator declaration, never a shape/name heuristic.
        if (prefill_projection_arithmetic == PrefillProjectionArithmetic::MInvariantFixedOrder &&
            (!device_id.is_cuda() || !B || B->native_type() != TensorType::FP32 ||
             !A || A->native_type() != TensorType::FP32 ||
             !C || C->native_type() != TensorType::FP32 || alpha != 1.0f || beta != 0.0f || bias || bias_tensor ||
             gate_input || do_swiglu || !output_range.empty() || request_rows || verifier_row_range ||
             projection_row_work || gated_norm || hc_down_output || hc_residual_down || hc_short_k_read ||
             hc_branch_norm_input || force_decode_equivalent_verifier_prefill || m <= 1))
            errors << "MInvariantFixedOrder requires one plain CUDA FP32 NxK prefill projection with M>1. "
                    << "(m=" << m << " n=" << n << " k=" << k
                    << " cuda=" << device_id.is_cuda()
                    << " fp32A=" << static_cast<int>(A ? A->native_type() : TensorType::FP32)
                    << " fp32B=" << static_cast<int>(B ? B->native_type() : TensorType::FP32)
                    << " fp32C=" << static_cast<int>(C ? C->native_type() : TensorType::FP32)
                    << " alpha=" << alpha << " beta=" << beta
                    << " bias=" << (bias != nullptr) << " bias_tensor=" << (bias_tensor != nullptr)
                    << " gate=" << (gate_input != nullptr) << " swiglu=" << do_swiglu
                    << " output_range=" << output_range.size()
                    << " request_rows=" << request_rows.has_value() << " verifier=" << verifier_row_range.has_value()
                    << " proj_work=" << projection_row_work.has_value() << " gated=" << gated_norm.has_value()
                    << " hc_down=" << hc_down_output.has_value() << " hc_res=" << hc_residual_down.has_value()
                    << " hc_short=" << hc_short_k_read.has_value()
                    << " hc_branch=" << (hc_branch_norm_input != nullptr)
                    << " force_decode=" << force_decode_equivalent_verifier_prefill << "). ";

        if (prefill_projection_arithmetic == PrefillProjectionArithmetic::MInvariantDecodeOperands &&
            (!device_id.is_cuda() || m <= 1 || !B || B->native_type() == TensorType::FP32 ||
             !A || A->native_type() != TensorType::FP32 || !C || C->native_type() != TensorType::FP32 ||
             alpha != 1.0f || beta != 0.0f || bias || bias_tensor || gate_input || do_swiglu ||
             !output_range.empty() || request_rows || verifier_row_range || projection_row_work ||
             gated_norm || hc_down_output || hc_residual_down || hc_short_k_read || hc_branch_norm_input ||
             force_decode_equivalent_verifier_prefill))
            errors << "MInvariantDecodeOperands requires one original non-FP32 CUDA NxK projection with M>1. ";

        // Check bias requirement
        if (bias_required)
        {
            const float *bias_data = getBiasData();
            if (!bias_data)
            {
                errors << "Bias is required but not provided (neither bias nor bias_tensor set). ";
            }
        }

        // Throw if any errors
        std::string error_str = errors.str();
        if (!error_str.empty())
        {
            throw std::runtime_error("[" + stage_name + "] Configuration error: " + error_str);
        }
    }

    // =============================================================================
    // GEMMStage Implementation
    // =============================================================================

    GEMMStage::GEMMStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if(params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::SingleQ8&&
            params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::TwoTermQ8)
            throw std::invalid_argument("GEMM activation operand precision is invalid");
        (void)typedProjectionBias(params_,params_.output_range.empty()?params_.n:static_cast<int>(params_.output_range.size()));
        initializeHCUpSubmissionIdentities();
        initializeGDNOutputResidualSubmissionIdentity();
        if(params_.projection_row_work) {
            params_.validate();
            if(params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::SingleQ8||
               params_.gate_input||params_.do_swiglu||params_.hc_residual_down||params_.bias||params_.bias_tensor||
               params_.alpha!=1.f||params_.beta!=0.f||
               (params_.m>1&&!params_.force_decode_equivalent_verifier_prefill)||
               params_.A->native_type()!=TensorType::FP32||params_.C->native_type()!=TensorType::FP32)
                throw std::invalid_argument("Causal query work requires a plain native decode projection and explicit grouped arithmetic for M>1");
            projection_row_work_=std::make_unique<ProjectionRowWorkBinding>(*params_.projection_row_work,
                params_.device_id,params_.m,params_.verifier_row_range,params_.request_rows);
        }
        if(params_.request_rows&&!projection_row_work_) {
            params_.validate();
            if(params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::SingleQ8)
                throw std::invalid_argument("Counted floating request rows do not support TwoTermQ8 activation arithmetic");
            if(params_.A->native_type()!=TensorType::FP32 || params_.C->native_type()!=TensorType::FP32 ||
                (params_.B->native_type()!=TensorType::FP32 && params_.B->native_type()!=TensorType::FP16 &&
                 params_.B->native_type()!=TensorType::BF16))
                throw std::invalid_argument("Counted projection requires native floating weights and FP32 rows/output");
            if(!validateMatrixExtent(dynamic_cast<const TensorBase *>(params_.A),"counted input A",params_.m,params_.k) ||
                !validateMatrixExtent(dynamic_cast<const TensorBase *>(params_.C),"counted output C",params_.m,params_.n))
                throw std::invalid_argument("Counted floating projection exceeds admitted source/output matrix");
        }
        if(params_.gated_norm) {
            if(params_.bias_required)throw std::invalid_argument("Gated-norm composite does not admit a bias declaration");
            params_.validate();
            const auto& norm=*params_.gated_norm;
            const auto binding=params_.prepared_store&&params_.prepared_ref
                ?params_.prepared_store->binding(*params_.prepared_ref):std::nullopt;
            if(!params_.device_id.is_rocm()||!gatedNormSingleQ8BatchedGeometry(params_.m,params_.k,norm.parameters)||
               params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::SingleQ8||
               !params_.A||!params_.B||!params_.C||!norm.gate||!norm.gamma||params_.A==params_.C||
               params_.A==norm.gate||params_.A==norm.gamma||params_.C==norm.gate||params_.C==norm.gamma||
               params_.A->native_type()!=TensorType::FP32||params_.C->native_type()!=TensorType::FP32||
               norm.gate->native_type()!=TensorType::FP32||norm.gamma->native_type()!=TensorType::FP32||
               !native_quantised_formats::forQuantType(tensorTypeName(params_.B->native_type()))||
               !params_.a_buffer_id||!params_.c_buffer_id||*params_.a_buffer_id==*params_.c_buffer_id||
               norm.gate_buffer==*params_.a_buffer_id||norm.gate_buffer==*params_.c_buffer_id||
               params_.alpha!=1.f||params_.beta!=0.f||params_.transpose_B||!params_.output_range.empty()||
               params_.hc_residual_down||params_.gate_input||params_.do_swiglu||params_.bias||params_.bias_tensor||
               params_.projection_row_work||params_.verifier_row_range||params_.request_rows||
               params_.force_decode_equivalent_verifier_prefill||!binding||!binding->immutable||
               binding->tensor!=params_.B||params_.prepared_ref->device!=params_.device_id||
               !validateMatrixExtent(dynamic_cast<const TensorBase*>(norm.gate),"gated norm gate",params_.m,params_.k)||
               norm.gamma->numel()<128)
                throw std::invalid_argument("Gated-norm SingleQ8 requires exact prepared ordinary ROCm, disjoint gate/gain/output and retained in-place FP32 ownership");
        }
        if (params_.prefill_projection_arithmetic == PrefillProjectionArithmetic::MInvariantFixedOrder)
        {
            params_.validate("GEMMStage");
            const auto *b_shape = params_.B;
            const bool weight_is_nk =
                b_shape && b_shape->shape().size() >= 2 &&
                b_shape->shape()[0] == static_cast<size_t>(params_.n) &&
                b_shape->shape()[1] == static_cast<size_t>(params_.k);
            if (!weight_is_nk)
                throw std::invalid_argument("MInvariantFixedOrder requires a weight stored as [N,K]");
        }
        if(params_.hc_down_output) {
            const auto& out=*params_.hc_down_output;
            const bool grouped=out.publication&&
                out.publication->producerProgram()==HCDownProducerProgram::GroupedM4Ordered;
            const bool exactRows=grouped
                ? params_.m==4&&params_.n==320&&params_.k==10240&&params_.verifier_row_range&&
                  params_.force_decode_equivalent_verifier_prefill&&!params_.hc_branch_norm_input&&
                  params_.verifier_row_range->captureIdentity()==out.publication->rows().captureIdentity()
                : params_.m==1&&!params_.verifier_row_range&&!params_.force_decode_equivalent_verifier_prefill;
            if(!out.publication||out.publication->raw()!=params_.C||!params_.device_id.is_rocm()||!exactRows||
               params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::SingleQ8||
               params_.hc_residual_down||params_.hc_short_k_read||params_.gated_norm||params_.alpha!=1.f||params_.beta!=0.f||
               params_.bias||params_.bias_tensor||params_.gate_input||params_.do_swiglu||params_.transpose_B||params_.projection_row_work||
               !params_.output_range.empty()||params_.request_rows||
               params_.n<64||params_.n>512||params_.n%32||params_.k%32||!params_.prepared_ref||!params_.prepared_store||
               !params_.a_buffer_id||!params_.c_buffer_id||out.activated_buffer==*params_.a_buffer_id||
               out.publication->activated()==params_.A)
                throw std::invalid_argument("HC reducer epilogue requires original ROCm native SingleQ8 reducer roles");
        }
        if(params_.hc_prepublished_down&&(!params_.hc_residual_down||params_.hc_down_output||
           params_.hc_prepublished_down->raw()!=params_.A||params_.hc_prepublished_down->activated()!=params_.hc_residual_down->activated))
            throw std::invalid_argument("HC up must consume its exact original reducer publication");
        if(params_.hc_branch_norm_input) {
            if(!params_.device_id.is_gpu()||params_.m<=0||
                (params_.m>1&&!params_.device_id.is_rocm())||
                params_.m!=params_.hc_branch_norm_input->rows()||
                params_.k!=params_.hc_branch_norm_input->width()||
                params_.device_id!=params_.hc_branch_norm_input->device()||
                params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::SingleQ8||
                params_.hc_residual_down||params_.hc_short_k_read||params_.gated_norm||params_.request_rows||
                params_.verifier_row_range||params_.projection_row_work||params_.force_decode_equivalent_verifier_prefill||
                !params_.output_range.empty()||params_.transpose_B||params_.alpha!=1.f||params_.beta!=0.f||
                params_.bias||params_.bias_tensor||params_.gate_input||params_.do_swiglu||
                !params_.a_buffer_id||!params_.c_buffer_id||!params_.prepared_store||!params_.prepared_ref||
                !params_.A||!params_.B||!params_.C||params_.A==params_.C||params_.A->native_type()!=TensorType::FP32||
                params_.C->native_type()!=TensorType::FP32)
                throw std::invalid_argument("HC norm SingleQ8 consumer requires its original plain prepared GPU projection");
            const auto binding=params_.prepared_store->binding(*params_.prepared_ref);
            if(!binding||!binding->immutable||binding->tensor!=params_.B||params_.prepared_ref->device!=params_.device_id||
                !native_quantised_formats::forQuantType(tensorTypeName(params_.B->native_type())))
                throw std::invalid_argument("HC norm SingleQ8 consumer requires its original immutable quantized source/ref");
        }
        if(params_.hc_short_k_read) {
            const auto& read=*params_.hc_short_k_read;
            const auto distinct=[&](const ITensor* a,const ITensor* b){return a&&b&&a!=b;};
            const bool validRows = (params_.m==1) ||
                (params_.device_id.is_rocm() && params_.m>1 && params_.m<=128 && (params_.n%8)==0);
            if(!params_.hc_residual_down||!params_.device_id.is_gpu()||!validRows||params_.n%4||
               params_.k<64||params_.k>512||params_.n<4*params_.k||
               !read.normalized||!read.mixed||read.normalized->native_type()!=TensorType::FP32||
               read.mixed->native_type()!=TensorType::FP32||
               !distinct(read.normalized,params_.A)||!distinct(read.normalized,params_.C)||
               !distinct(read.normalized,params_.hc_residual_down->activated)||
               !distinct(read.mixed,params_.A)||!distinct(read.mixed,params_.C)||
               !distinct(read.mixed,params_.hc_residual_down->activated)||!distinct(read.mixed,read.normalized)||
               !params_.a_buffer_id||!params_.c_buffer_id||
               read.normalized_buffer==*params_.a_buffer_id||read.normalized_buffer==*params_.c_buffer_id||
               read.normalized_buffer==params_.hc_residual_down->buffer||
               read.mixed_buffer==*params_.a_buffer_id||read.mixed_buffer==*params_.c_buffer_id||
               read.mixed_buffer==params_.hc_residual_down->buffer||read.mixed_buffer==read.normalized_buffer||
               !validateMatrixExtent(read.normalized,"HC short-K normalized",params_.m,params_.n)||
               !validateMatrixExtent(read.mixed,"HC short-K mixed",params_.m,params_.n/4))
                throw std::invalid_argument("HC short-K read requires a closed distinct GPU four-branch operation");
        }
        if(params_.hc_residual_down) {
            // HC's builder supplies the already-local source/ref. Resolving a
            // generic output slice could create a new prepared kernel during
            // address-only capture preparation, so this typed operation rejects it.
            if(!params_.output_range.empty())
                throw std::invalid_argument("HC publication requires already-local prepared weights; output_range is unsupported");
            const auto& hc=*params_.hc_residual_down;
            const auto binding=params_.prepared_store&&params_.prepared_ref
                ?params_.prepared_store->binding(*params_.prepared_ref):std::nullopt;
            if(!binding||binding->tensor!=params_.B||params_.prepared_ref->device!=params_.device_id)
                throw std::invalid_argument("HC publication requires its exact prepared source/ref participant");
            validateHCResidualDownRows(params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(params_.m)),params_.m);
            if(params_.quantized_operand_precision!=QuantizedActivationOperandPrecision::TwoTermQ8||
               !hc.activated||hc.activated->native_type()!=TensorType::FP32||!params_.a_buffer_id||
               !params_.c_buffer_id||params_.request_rows||params_.transpose_B||params_.do_swiglu||
               hc.activated==params_.C||hc.buffer==*params_.c_buffer_id||
               ((hc.activated==params_.A)!=(hc.buffer==*params_.a_buffer_id))||
               !validateMatrixExtent(hc.activated,"HC activated",params_.m,params_.k))
                throw std::invalid_argument("HC publication requires exact TwoTerm geometry and unambiguous arena ownership");
        }
        if(params_.quantized_operand_precision==QuantizedActivationOperandPrecision::TwoTermQ8) {
            validateQ8ResidualCorrectionGeometry(params_.m,params_.n,params_.k);
            if(!params_.A||!params_.B||!params_.C||params_.A==params_.C||params_.gate_input||params_.bias||params_.bias_tensor||
                params_.alpha!=1.f||params_.beta!=0.f||params_.A->native_type()!=TensorType::FP32||
                params_.C->native_type()!=TensorType::FP32)
                throw std::invalid_argument("Two-term Q8 requires a plain prepared native quantized projection with distinct FP32 operands");
            (void)requireQ8ResidualSourceFormat(tensorTypeName(params_.B->native_type()),params_.m,
                params_.output_range.empty()?params_.n:static_cast<int>(params_.output_range.size()),params_.k);
            validateQ8ResidualTensorCapacities(params_.m,params_.output_range.empty()?params_.n:static_cast<int>(params_.output_range.size()),
                params_.k,params_.A->numel(),params_.C->numel());
            const auto*input=dynamic_cast<const TensorBase*>(params_.A);
            const auto*output=dynamic_cast<const TensorBase*>(params_.C);
            // Construction can precede arena materialization. Validate any
            // already prepared addresses now; the operation repeats this check
            // against the eventual exact pointers before its first launch.
            const bool hostPrepared=params_.device_id.is_cpu()&&input&&output&&input->isHostValid()&&output->isHostValid();
            const void*inputPointer=hostPrepared?input->data():params_.device_id.is_gpu()?params_.A->gpu_data_ptr():nullptr;
            const void*outputPointer=hostPrepared?output->data():params_.device_id.is_gpu()?params_.C->gpu_data_ptr():nullptr;
            if(inputPointer&&outputPointer) {
                const auto outputWidth=params_.output_range.empty()?params_.n:static_cast<int>(params_.output_range.size());
                const std::array writes{Q8ResidualStorageSpan{outputPointer,static_cast<std::size_t>(params_.m)*outputWidth*sizeof(float),alignof(float)}};
                const std::array reads{Q8ResidualStorageSpan{inputPointer,static_cast<std::size_t>(params_.m)*params_.k*sizeof(float),alignof(float)}};
                validateQ8ResidualStorage(writes,reads);
            }
        }
    }

    struct GEMMStage::RetainedCPUSingleRowState
    {
        const cpu::native_quantised::CPUNativeQuantisedGemmKernel *kernel = nullptr;
        cpu::native_quantised::CPUNativeQuantisedGemmKernel::RetainedSingleRowBinding binding{};
        ITensorGemm *generic_kernel = nullptr;
        const TensorBase *generic_a = nullptr;
        TensorBase *generic_c = nullptr;
        gemm::FloatingPointGemmKernel *floating_kernel = nullptr;
        const TensorBase *floating_a = nullptr;
        TensorBase *floating_c = nullptr;
        bool floating_transpose_b = true;
        int effective_n = 0;
        bool ready = false;
        bool generic_two_term = false;
        bool generic_verifier_de = false;
    };

    GEMMStage::~GEMMStage() = default;

    IComputeStage::CPURetainedTeamMode GEMMStage::cpuRetainedTeamMode() const noexcept
    {
        const bool static_verifier_rows =
            !params_.verifier_row_range.has_value() ||
            (params_.verifier_row_range->physicalRows() == params_.m &&
             params_.verifier_row_range->capacity() == params_.m &&
             params_.verifier_row_range->countOwner() == nullptr);
        if (params_.device_id.is_gpu() || params_.m < 1 ||
            params_.projection_row_work || params_.request_rows ||
            !static_verifier_rows ||
            params_.gated_norm || params_.hc_branch_norm_input || params_.hc_down_output ||
            params_.hc_prepublished_down || params_.hc_short_k_read ||
            params_.gate_input || params_.do_swiglu ||
            params_.bias || params_.bias_tensor ||
            params_.alpha != 1.0f || params_.beta != 0.0f ||
            !params_.A || !params_.B || !params_.C ||
            params_.A->native_type() != TensorType::FP32 ||
            params_.C->native_type() != TensorType::FP32 ||
            !params_.prepared_store || !params_.prepared_ref.has_value())
        {
            return CPURetainedTeamMode::None;
        }
        const auto *b_base = dynamic_cast<const TensorBase *>(params_.B);
        if (!b_base)
            return CPURetainedTeamMode::None;
        const int effective_n =
            !params_.output_range.empty() ? static_cast<int>(params_.output_range.size()) : params_.n;
        const TensorType b_type = b_base->native_type();
        const bool is_native_quantised =
            native_quantised_formats::forQuantType(tensorTypeName(b_type)) != nullptr;
        const bool is_floating_fp32_retained =
            (b_type == TensorType::FP32) &&
            (params_.m >= 2 ||
             gemm::usesFixedTreeSkinnyFP32(
                 effective_n,
                 params_.k,
                 effectiveTransposeBForWeight(b_base, effective_n, params_.k, params_.transpose_B)));
        const bool is_floating =
            (b_type == TensorType::BF16 || b_type == TensorType::FP16 || is_floating_fp32_retained) &&
            !params_.hc_residual_down &&
            params_.quantized_operand_precision != QuantizedActivationOperandPrecision::TwoTermQ8;
        if (!is_native_quantised && !is_floating)
            return CPURetainedTeamMode::None;
        if (is_native_quantised && !getWorkspace())
            return CPURetainedTeamMode::None;
        if (params_.hc_residual_down &&
            params_.hc_residual_down->verifier_kernel_policy != LocalGPUExpertKernelPolicy::Generic)
        {
            return CPURetainedTeamMode::None;
        }
        return CPURetainedTeamMode::CollectiveTeam;
    }

    void GEMMStage::prepareForRetainedTeam(IDeviceContext *)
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
        retained_cpu_state_->kernel = nullptr;
        retained_cpu_state_->generic_kernel = nullptr;
        retained_cpu_state_->generic_a = nullptr;
        retained_cpu_state_->generic_c = nullptr;
        retained_cpu_state_->floating_kernel = nullptr;
        retained_cpu_state_->generic_two_term = false;
        retained_cpu_state_->generic_verifier_de = false;

        const bool is_sliced = !params_.output_range.empty();
        const int effective_n = is_sliced ? static_cast<int>(params_.output_range.size()) : params_.n;
        if (!cache_resolved_)
        {
            cached_gemm_ = resolvePreparedGemmForStage("GEMMStage", params_, is_sliced);
            if (!cached_gemm_)
                return;
            cache_resolved_ = true;
        }
        const auto *a_base = dynamic_cast<const TensorBase *>(params_.A);
        auto *c_base = dynamic_cast<TensorBase *>(params_.C);
        const auto *b_base = dynamic_cast<const TensorBase *>(params_.B);
        if (!a_base || !c_base || !b_base)
            return;

        if (auto *native_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(cached_gemm_))
        {
            TensorBase *hc_activated = params_.hc_residual_down ? params_.hc_residual_down->activated : nullptr;
            const bool two_term =
                params_.quantized_operand_precision == QuantizedActivationOperandPrecision::TwoTermQ8;
            if (params_.m == 1)
            {
                if (!native_kernel->prepareSingleRowRetainedBinding(
                        a_base, c_base, hc_activated, effective_n, params_.k,
                        two_term, getWorkspace(), retained_cpu_state_->binding))
                {
                    return;
                }
                retained_cpu_state_->kernel = native_kernel;
                retained_cpu_state_->effective_n = effective_n;
                retained_cpu_state_->ready = true;
                return;
            }
            if (!validateMatrixExtent(a_base, "A", params_.m, params_.k) ||
                !validateMatrixExtent(c_base, "C", params_.m, effective_n))
            {
                return;
            }
            retained_cpu_state_->generic_kernel = native_kernel;
            retained_cpu_state_->generic_a = a_base;
            retained_cpu_state_->generic_c = c_base;
            retained_cpu_state_->generic_two_term = two_term;
            retained_cpu_state_->generic_verifier_de =
                params_.force_decode_equivalent_verifier_prefill;
            retained_cpu_state_->effective_n = effective_n;
            retained_cpu_state_->ready = true;
            return;
        }
        if (auto *fp_kernel = dynamic_cast<gemm::FloatingPointGemmKernel *>(cached_gemm_))
        {
            const TensorType b_type = b_base->native_type();
            const bool fp32_ok =
                (b_type == TensorType::FP32) &&
                (params_.m >= 2 ||
                 gemm::usesFixedTreeSkinnyFP32(
                     effective_n, params_.k,
                     effectiveTransposeBForWeight(b_base, effective_n, params_.k, params_.transpose_B)));
            if ((b_type != TensorType::BF16 && b_type != TensorType::FP16 && !fp32_ok) ||
                !validateMatrixExtent(a_base, "A", params_.m, params_.k) ||
                !validateMatrixExtent(c_base, "C", params_.m, effective_n))
            {
                return;
            }
            if (params_.m == 1)
            {
                retained_cpu_state_->floating_kernel = fp_kernel;
                retained_cpu_state_->floating_a = a_base;
                retained_cpu_state_->floating_c = c_base;
                retained_cpu_state_->floating_transpose_b =
                    effectiveTransposeBForWeight(b_base, effective_n, params_.k, params_.transpose_B);
                retained_cpu_state_->effective_n = effective_n;
                retained_cpu_state_->ready = true;
                return;
            }
            retained_cpu_state_->generic_kernel = fp_kernel;
            retained_cpu_state_->generic_a = a_base;
            retained_cpu_state_->generic_c = c_base;
            retained_cpu_state_->floating_transpose_b =
                effectiveTransposeBForWeight(b_base, effective_n, params_.k, params_.transpose_B);
            retained_cpu_state_->generic_verifier_de =
                params_.force_decode_equivalent_verifier_prefill;
            retained_cpu_state_->effective_n = effective_n;
            retained_cpu_state_->ready = true;
        }
    }

    /** @copydoc GEMMStage::hcActivatedOutput */
    TensorBase* GEMMStage::hcActivatedOutput() const {
        return params_.hc_down_output?params_.hc_down_output->publication->activated():params_.hc_residual_down->activated;
    }

    GEMMStage::HCNativePublicationIdentity GEMMStage::currentHCNativePublicationIdentity() const
    {
        if((!params_.hc_residual_down&&!params_.hc_down_output)||!params_.device_id.is_gpu())
            throw std::logic_error("HC native binding requires its declared GPU operation");
        auto* workspace=getWorkspace();
        if(!workspace||workspace->device()!=params_.device_id||!workspace->isAllocated())
            throw std::logic_error("HC native binding requires its admitted participant workspace");
        const auto source=params_.prepared_store&&params_.prepared_ref
            ?params_.prepared_store->binding(*params_.prepared_ref):std::nullopt;
        if(!source||!source->immutable||source->tensor!=params_.B||params_.prepared_ref->device!=params_.device_id)
            throw std::logic_error("HC native binding lost its original immutable prepared source");
        HCNativePublicationIdentity result;result.workspace_id=workspace->id();
        // Constructor admission guarantees already-local geometry. This direct
        // lookup cannot populate the generic sliced-kernel cache.
        result.engine=params_.prepared_store->gemmKernel(*params_.prepared_ref);
        if(!result.engine)throw std::logic_error("HC native binding lost its prepared engine");
        DeviceNativeQuantisedMatrixDesc weights;
        if(!result.engine->inspectPreparedNativeQuantisedMatrixDesc(weights))
            throw std::logic_error("HC native binding requires already prepared native source planes");
        const int columns=params_.output_range.empty()?params_.n:static_cast<int>(params_.output_range.size());
        (void)requireQ8ResidualNativeMatrix(weights,params_.m,columns,params_.k);
        if((params_.hc_short_k_read||params_.hc_down_output)&&weights.codebook_id!=19)
            throw std::logic_error("HC short-K read requires the original signed-Q8 execution source");
        if(params_.hc_down_output) {
            const auto& publication=*params_.hc_down_output->publication;
            publication.validatePrepared();
            result.hc_down_program=static_cast<std::uint64_t>(publication.producerProgram());
            if(const auto* producer=publication.preparedProducer())
                result.hc_down_functions={producer->producerResources().function,producer->reducerResources().function};
        }
        result.weight_planes={weights.payload,weights.scales,weights.mins,weights.emins};
        result.weight_geometry={static_cast<uint64_t>(weights.n),static_cast<uint64_t>(weights.k),
            weights.blocks_per_row,weights.codebook_id,weights.allocation_payload_bytes_per_block,
            weights.allocation_has_mins,weights.allocation_has_emins,weights.source_codebook_id,
            weights.source_is_superblock,weights.source_identity_present,weights.metadata_layout,weights.reserved_tail};
        const std::array<const TensorBase*,5> tensors{dynamic_cast<const TensorBase*>(params_.A),
            hcActivatedOutput(),dynamic_cast<const TensorBase*>(params_.C),
            params_.hc_short_k_read?params_.hc_short_k_read->normalized:nullptr,
            params_.hc_short_k_read?params_.hc_short_k_read->mixed:nullptr};
        for(size_t i=0;i<tensors.size();++i) {
            const auto* tensor=tensors[i];
            if(i>=3&&!params_.hc_short_k_read)continue;
            if(!tensor||tensor->current_device()!=std::optional{params_.device_id}||!tensor->gpu_data_ptr())
                throw std::logic_error("HC native operand was not allocation-prebound");
            result.pointers[i]=tensor->gpu_data_ptr();result.bytes[i]=tensor->size_bytes();result.types[i]=tensor->native_type();
        }
        const std::array names{&kGPUProjectionPrimaryQ8,&kGPUProjectionResidualQ8,
            &kGPUProjectionPrimaryQ8Scales,&kGPUProjectionResidualQ8Scales};
        const size_t values=static_cast<size_t>(params_.m)*(params_.hc_down_output?params_.n:params_.k);
        for(size_t i=0;i<names.size();++i) {
            result.pointers[i+5]=workspace->getBuffer(*names[i]);result.bytes[i+5]=workspace->getBufferSize(*names[i]);
            if(!result.pointers[i+5]||result.bytes[i+5]<(i<2?values:values/32*sizeof(float)))
                throw std::logic_error("HC native binding has incomplete admitted banks");
        }
        return result;
    }

    void GEMMStage::requireHCNativePublicationBinding() const
    {
        if(!hc_native_binding_)
            throw std::logic_error("HC captured publication operands changed after launch preparation");
        // Fast path when PreparedWeightStore mutationEpoch() and workspace ID are unchanged:
        // avoids 2x shared_mutex acquisitions per HC stage on every replay token while still
        // validating exact workspace, stream, tensor pointers/leases, hc_down publication, and banks.
        const std::uint64_t store_epoch=params_.prepared_store?params_.prepared_store->mutationEpoch():0u;
        auto* workspace=getWorkspace();
        const bool store_unchanged=(store_epoch!=0u && store_epoch==hc_native_binding_->validated_store_epoch &&
            workspace && workspace->device()==params_.device_id && workspace->isAllocated() &&
            workspace->id()==hc_native_binding_->identity.workspace_id);
        if(!store_unchanged) {
            if(hc_native_binding_->identity!=currentHCNativePublicationIdentity())
                throw std::logic_error("HC captured publication operands changed after launch preparation");
            hc_native_binding_->validated_store_epoch=store_epoch;
        } else if(params_.hc_down_output) {
            const auto& publication=*params_.hc_down_output->publication;
            publication.validatePrepared();
            const auto* producer=publication.preparedProducer();
            const std::array<const void*,2> fns=producer
                ? std::array<const void*,2>{producer->producerResources().function,producer->reducerResources().function}
                : std::array<const void*,2>{nullptr,nullptr};
            if(static_cast<std::uint64_t>(publication.producerProgram())!=hc_native_binding_->identity.hc_down_program ||
               fns!=hc_native_binding_->identity.hc_down_functions)
                throw std::logic_error("HC captured publication operands changed after launch preparation");
        }
        // Session reset may clear the host execution stream without changing a
        // retained graph. A subsequent non-null binding must remain exact.
        if(hasGPUStream()&&requireGPUStream()!=hc_native_binding_->stream)
            throw std::logic_error("HC captured publication changed its recording stream");
        const std::array<const TensorBase*,5> tensors{dynamic_cast<const TensorBase*>(params_.A),
            hcActivatedOutput(),dynamic_cast<const TensorBase*>(params_.C),
            params_.hc_short_k_read?params_.hc_short_k_read->normalized:nullptr,
            params_.hc_short_k_read?params_.hc_short_k_read->mixed:nullptr};
        for(size_t i=0;i<tensors.size();++i) {
            if(i>=3&&!params_.hc_short_k_read)continue;
            if(!tensors[i] || tensors[i]->gpu_data_ptr()!=hc_native_binding_->identity.pointers[i] ||
               tensors[i]->size_bytes()!=hc_native_binding_->identity.bytes[i] ||
               tensors[i]->native_type()!=hc_native_binding_->identity.types[i] ||
               tensors[i]->shape()!=hc_native_binding_->shapes[i] || !hc_native_binding_->operands[i])
                throw std::logic_error("HC captured publication tensor shape/owner changed after preparation");
            TransferEngine{}.requireCapturedDeviceStorage(*hc_native_binding_->operands[i],
                *tensors[i],params_.device_id,hc_native_binding_->identity.bytes[i]);
        }
        for(size_t i=0;i<hc_native_binding_->banks.size();++i) {
            const auto& lease=hc_native_binding_->banks[i];
            if(!lease||lease->device()!=params_.device_id||lease->data()!=hc_native_binding_->identity.pointers[i+5]||
               lease->sizeBytes()!=hc_native_binding_->identity.bytes[i+5])
                throw std::logic_error("HC captured publication lost its original workspace allocation lease");
        }
    }

    namespace {
    /** @brief Original consumed scratch names; all sizes come from the engine's existing BOM. */
    const std::array<const char*,5> gatedNormBanks{GemmWorkspaceBuffers::QUANT_A,
        GemmWorkspaceBuffers::SCALES_A_BLOCKWISE,GemmWorkspaceBuffers::SUMS_A_BLOCKWISE,
        GemmWorkspaceBuffers::ROCM_SCATTER_PARTIAL,GemmWorkspaceBuffers::SCALES_A};
    }

    GEMMStage::GatedNormIdentity GEMMStage::currentGatedNormIdentity() const
    {
        if(!params_.gated_norm||!params_.device_id.is_rocm())
            throw std::logic_error("Gated-norm binding requires its declared ROCm operation");
        auto* workspace=getWorkspace();
        if(!workspace||workspace->device()!=params_.device_id||!workspace->isAllocated())
            throw std::logic_error("Gated-norm binding requires its original admitted workspace");
        const auto source=params_.prepared_store&&params_.prepared_ref
            ?params_.prepared_store->binding(*params_.prepared_ref):std::nullopt;
        if(!source||!source->immutable||source->tensor!=params_.B||params_.prepared_ref->device!=params_.device_id)
            throw std::logic_error("Gated-norm binding lost its original immutable prepared source");
        GatedNormIdentity result;result.workspace_id=workspace->id();
        result.engine=params_.prepared_store->gemmKernel(*params_.prepared_ref);
        DeviceNativeQuantisedMatrixDesc weights;
        if(!result.engine||!result.engine->inspectPreparedNativeQuantisedMatrixDesc(weights))
            throw std::logic_error("Gated-norm binding requires original prepared native source planes");
        (void)requireQ8ResidualNativeMatrix(weights,params_.m,params_.n,params_.k);
        result.weight_planes={weights.payload,weights.scales,weights.mins,weights.emins};
        result.weight_geometry={static_cast<uint64_t>(weights.n),static_cast<uint64_t>(weights.k),
            weights.blocks_per_row,weights.codebook_id,weights.allocation_payload_bytes_per_block,
            weights.allocation_has_mins,weights.allocation_has_emins,weights.source_codebook_id,
            weights.source_is_superblock,weights.source_identity_present,weights.metadata_layout,weights.reserved_tail};
        const std::array<const TensorBase*,4> tensors{dynamic_cast<const TensorBase*>(params_.A),
            dynamic_cast<const TensorBase*>(params_.gated_norm->gate),
            dynamic_cast<const TensorBase*>(params_.gated_norm->gamma),dynamic_cast<const TensorBase*>(params_.C)};
        for(size_t i=0;i<tensors.size();++i) {
            if(!tensors[i]||tensors[i]->current_device()!=std::optional{params_.device_id}||!tensors[i]->gpu_data_ptr())
                throw std::logic_error("Gated-norm operands were not allocation-prebound");
            result.pointers[i]=tensors[i]->gpu_data_ptr();
            const auto needed=static_cast<size_t>(i==2?128:(i==3?static_cast<size_t>(params_.m)*params_.n:static_cast<size_t>(params_.m)*params_.k))*sizeof(float);
            result.bytes[i]=std::max(tensors[i]->size_bytes(),needed);result.types[i]=tensors[i]->native_type();
        }
        auto* consumer=dynamic_cast<IWorkspaceConsumer*>(result.engine);
        if(!consumer||consumer->getWorkspace()!=workspace)
            throw std::logic_error("Gated-norm binding requires the prepared engine's exact bound workspace");
        const auto requirements=consumer->getWorkspaceRequirements(params_.m,params_.n,params_.k);
        for(size_t i=0;i<gatedNormBanks.size();++i) {
            const auto* need=requirements.find(gatedNormBanks[i]);
            result.pointers[i+4]=workspace->getBuffer(gatedNormBanks[i]);
            result.bytes[i+4]=workspace->getBufferSize(gatedNormBanks[i]);
            if(!need||!result.pointers[i+4]||result.bytes[i+4]<need->size_bytes)
                throw std::logic_error("Gated-norm binding lacks an original admitted quantization/projection bank");
        }
        const int* livePtr = params_.prefill_live_rows ? params_.prefill_live_rows->countOwner() : nullptr;
        result.engine->validate_gated_rmsnorm_single_q8({*const_cast<TensorBase*>(tensors[0]),
            *tensors[1],*tensors[2],params_.gated_norm->parameters,params_.m,livePtr},
            const_cast<TensorBase*>(tensors[3]),params_.n,params_.k,workspace);
        return result;
    }

    void GEMMStage::requireGatedNormBinding() const
    {
        if(!gated_norm_binding_||gated_norm_binding_->identity!=currentGatedNormIdentity())
            throw std::logic_error("Gated-norm captured operands changed after launch preparation");
        if(hasGPUStream()&&requireGPUStream()!=gated_norm_binding_->stream)
            throw std::logic_error("Gated-norm captured recording stream changed");
        const std::array<const TensorBase*,4> tensors{dynamic_cast<const TensorBase*>(params_.A),
            dynamic_cast<const TensorBase*>(params_.gated_norm->gate),
            dynamic_cast<const TensorBase*>(params_.gated_norm->gamma),dynamic_cast<const TensorBase*>(params_.C)};
        for(size_t i=0;i<tensors.size();++i) {
            if(tensors[i]->shape()!=gated_norm_binding_->shapes[i]||!gated_norm_binding_->operands[i])
                throw std::logic_error("Gated-norm captured shape or storage owner changed");
            TransferEngine{}.requireCapturedDeviceStorage(*gated_norm_binding_->operands[i],*tensors[i],
                params_.device_id,gated_norm_binding_->identity.bytes[i]);
        }
        for(size_t i=0;i<gatedNormBanks.size();++i) {
            const auto& lease=gated_norm_binding_->banks[i];
            if(!lease||lease->device()!=params_.device_id||lease->data()!=gated_norm_binding_->identity.pointers[i+4]||
               lease->sizeBytes()!=gated_norm_binding_->identity.bytes[i+4])
                throw std::logic_error("Gated-norm captured workspace owner changed");
        }
    }

    bool GEMMStage::prepareGatedNormBinding(IDeviceContext* ctx,void* stream)
    {
        (void)ExplicitGPUStream(stream);
        if(!ctx||ctx->deviceId()!=params_.device_id||requireGPUStream()!=stream||isGraphCaptureActive())
            throw std::logic_error("Gated-norm preparation requires its exact context/stream before capture");
        auto* engine=params_.prepared_store->gemmKernel(*params_.prepared_ref);
        if(!engine)throw std::logic_error("Gated-norm preparation lost its prepared engine");
        bindStageStream(engine);
        if(gated_norm_binding_) {requireGatedNormBinding();return true;}
        const auto& norm=*params_.gated_norm;
        const int* livePtr = params_.prefill_live_rows ? params_.prefill_live_rows->countOwner() : nullptr;
        engine->validate_gated_rmsnorm_single_q8({*const_cast<TensorBase*>(dynamic_cast<const TensorBase*>(params_.A)),
            *dynamic_cast<const TensorBase*>(norm.gate),*dynamic_cast<const TensorBase*>(norm.gamma),norm.parameters,
            params_.m,livePtr},
            dynamic_cast<TensorBase*>(params_.C),params_.n,params_.k,getWorkspace());
        GatedNormBinding binding;binding.identity=currentGatedNormIdentity();binding.stream=stream;
        const std::array<const TensorBase*,4> tensors{dynamic_cast<const TensorBase*>(params_.A),
            dynamic_cast<const TensorBase*>(params_.gated_norm->gate),
            dynamic_cast<const TensorBase*>(params_.gated_norm->gamma),dynamic_cast<const TensorBase*>(params_.C)};
        for(size_t i=0;i<tensors.size();++i) {
            binding.shapes[i]=tensors[i]->shape();binding.operands[i]=TransferEngine{}.retainCapturedDeviceStorage(
                *tensors[i],params_.device_id,binding.identity.bytes[i]);
        }
        for(size_t i=0;i<gatedNormBanks.size();++i)
            binding.banks[i]=getWorkspace()->retainBuffer(gatedNormBanks[i],0,binding.identity.bytes[i+4]);
        gated_norm_binding_.emplace(std::move(binding));requireGatedNormBinding();return true;
    }

    void GEMMStage::requireHCDownInputSource() const
    {
        if(!hc_down_input_source_)
            throw std::logic_error("HC norm SingleQ8 consumer lost its exact prepared source descriptor");
        const std::uint64_t store_epoch=params_.prepared_store?params_.prepared_store->mutationEpoch():0u;
        if(store_epoch!=0u && store_epoch==hc_down_input_source_epoch_)
            return;
        const auto binding=params_.prepared_store&&params_.prepared_ref?params_.prepared_store->binding(*params_.prepared_ref):std::nullopt;
        auto* engine=binding&&binding->immutable&&binding->tensor==params_.B&&params_.prepared_ref->device==params_.device_id
            ?params_.prepared_store->gemmKernel(*params_.prepared_ref):nullptr;
        DeviceNativeQuantisedMatrixDesc current;
        if(!engine||!engine->inspectPreparedNativeQuantisedMatrixDesc(current)||
           std::bit_cast<std::array<std::uint64_t,7>>(current)!=std::bit_cast<std::array<std::uint64_t,7>>(*hc_down_input_source_))
            throw std::logic_error("HC norm SingleQ8 consumer lost its exact prepared source descriptor");
        hc_down_input_source_epoch_=store_epoch;
    }

    bool GEMMStage::prepareGraphLaunch(IDeviceContext* ctx,void* stream)
    {
        if(params_.hc_branch_norm_input) {
            (void)ExplicitGPUStream(stream);
            if(!ctx||ctx->deviceId()!=params_.device_id||requireGPUStream()!=stream||isGraphCaptureActive())
                throw std::logic_error("HC norm SingleQ8 consumer requires exact cold context/stream preparation");
            params_.hc_branch_norm_input->prepare(stream);
            params_.hc_branch_norm_input->validateConsumer(*dynamic_cast<const TensorBase*>(params_.A),*dynamic_cast<const TensorBase*>(params_.C),getWorkspace(),stream);
            if(!hc_down_input_source_) {
                auto* engine=params_.prepared_store->gemmKernel(*params_.prepared_ref);DeviceNativeQuantisedMatrixDesc source;
                if(!engine||!engine->inspectPreparedNativeQuantisedMatrixDesc(source))
                    throw std::logic_error("HC norm SingleQ8 consumer has no original prepared source");
                (void)requireQ8ResidualNativeMatrix(source,params_.m,params_.n,params_.k);hc_down_input_source_=source;
            }
            requireHCDownInputSource();
        }
        if(params_.gated_norm)return prepareGatedNormBinding(ctx,stream);
        if(projection_row_work_&&params_.device_id.is_cpu()) {
            if(!ctx||ctx->deviceId()!=params_.device_id||stream||isGraphCaptureActive())
                throw std::logic_error("CPU projection work requires its exact host preparation boundary");
            projection_row_work_->prepare(getWorkspace(),nullptr);
        }
        if(projection_row_work_&&params_.device_id.is_gpu()) {
            (void)ExplicitGPUStream(stream);
            if(!ctx||ctx->deviceId()!=params_.device_id||requireGPUStream()!=stream||isGraphCaptureActive())
                throw std::logic_error("Projection row work requires its exact context and stream before capture");
            projection_row_work_->prepare(getWorkspace(),stream);
        }
        if(params_.hc_down_output) {
            (void)ExplicitGPUStream(stream);
            if(!ctx||ctx->deviceId()!=params_.device_id||!getWorkspace()||requireGPUStream()!=stream||isGraphCaptureActive())
                throw std::logic_error("HC down reducer preparation requires exact cold context/workspace/stream");
            params_.hc_down_output->publication->prepare(*getWorkspace(),stream);
        }
        if(params_.hc_prepublished_down)params_.hc_prepublished_down->validate(getWorkspace(),stream);
        if((!params_.hc_residual_down&&!params_.hc_down_output)||!params_.device_id.is_gpu())return true;
        (void)ExplicitGPUStream(stream);
        if(!ctx||ctx->deviceId()!=params_.device_id||requireGPUStream()!=stream||isGraphCaptureActive())
            throw std::logic_error("HC launch preparation requires the exact context outside capture");
        if(hc_native_binding_) {
            requireHCNativePublicationBinding();
            if(hc_native_binding_->stream!=stream)
                throw std::logic_error("HC launch preparation cannot replace its retained recording stream");
            return true;
        }
        HCNativePublicationBinding binding;binding.identity=currentHCNativePublicationIdentity();binding.stream=stream;
        const std::array<const TensorBase*,5> tensors{dynamic_cast<const TensorBase*>(params_.A),
            hcActivatedOutput(),dynamic_cast<const TensorBase*>(params_.C),
            params_.hc_short_k_read?params_.hc_short_k_read->normalized:nullptr,
            params_.hc_short_k_read?params_.hc_short_k_read->mixed:nullptr};
        for(size_t i=0;i<tensors.size();++i) {
            if(i>=3&&!params_.hc_short_k_read)continue;
            binding.shapes[i]=tensors[i]->shape();
            binding.operands[i]=TransferEngine{}.retainCapturedDeviceStorage(
                *tensors[i],params_.device_id,binding.identity.bytes[i]);
        }
        const std::array names{&kGPUProjectionPrimaryQ8,&kGPUProjectionResidualQ8,
            &kGPUProjectionPrimaryQ8Scales,&kGPUProjectionResidualQ8Scales};
        for(size_t i=0;i<names.size();++i)
            binding.banks[i]=getWorkspace()->retainBuffer(*names[i],0,binding.identity.bytes[i+5]);
        // Publish once only after every metadata check and ownership acquisition
        // succeeded. Leases reuse original allocation/PMA owners, never new bytes.
        hc_native_binding_.emplace(std::move(binding));
        requireHCNativePublicationBinding();
        return true;
    }

    uint64_t GEMMStage::graphCaptureVariantSignature() const
    {
        // Fixed-row terminal HC has no count pointer, but still embeds a nonordinary
        // projection entry. Only the ordinary policy may use the empty variant.
        if(params_.prefill_projection_arithmetic == PrefillProjectionArithmetic::Ordinary &&
           params_.quantized_operand_precision==QuantizedActivationOperandPrecision::SingleQ8 &&
           !params_.verifier_row_range && !params_.prefill_live_rows && !params_.request_rows && !projection_row_work_ && !params_.gated_norm && !params_.hc_down_output && !params_.hc_branch_norm_input)return 0;
        if(params_.hc_branch_norm_input) {
            params_.hc_branch_norm_input->validateConsumer(*dynamic_cast<const TensorBase*>(params_.A),*dynamic_cast<const TensorBase*>(params_.C),getWorkspace(),hasGPUStream()?requireGPUStream():nullptr);
            if(hc_down_input_source_)requireHCDownInputSource();
        }
        if((params_.hc_residual_down||params_.hc_down_output)&&params_.device_id.is_gpu()&&hc_native_binding_)
            requireHCNativePublicationBinding();
        if(params_.gated_norm&&gated_norm_binding_)requireGatedNormBinding();
        // Preserve the qualified HC quantizer/scalars, then identify one sealed
        // row alternative. Count pointer/geometry are immutable recording data;
        // execution-owned count values never enter graph identity.
        uint64_t signature=0x5138524553320002ULL;
        const auto mix=[&](uint64_t value){signature^=value+0x9e3779b97f4a7c15ULL+(signature<<6)+(signature>>2);};
        const auto backend=params_.device_id.type;
        const auto quantizer=backend==DeviceType::CPU?Q8ResidualQuantizerPolicy::CPUHalfAfterQuantization:
            backend==DeviceType::CUDA?Q8ResidualQuantizerPolicy::CUDAFloatScaleNativeReciprocal:Q8ResidualQuantizerPolicy::ROCmFiniteHalfNativeReciprocal;
        mix(static_cast<uint64_t>(params_.quantized_operand_precision));
        mix(static_cast<uint64_t>(quantizer));mix(static_cast<uint64_t>(backend));mix(params_.device_id.ordinal);
        mix(params_.m);mix(params_.n);mix(params_.k);mix(params_.output_range.start);mix(params_.output_range.end);
        if(projection_row_work_) {
            mix(projection_row_work_->signature());
            if(projection_row_work_->prepared())projection_row_work_->requirePrepared(getWorkspace(),
                hasGPUStream()?requireGPUStream():projection_row_work_->recordingStream());
        }
        mix(reinterpret_cast<std::uintptr_t>(params_.A));mix(reinterpret_cast<std::uintptr_t>(params_.B));
        mix(reinterpret_cast<std::uintptr_t>(params_.C));mix(params_.force_decode_equivalent_verifier_prefill);
        mix(static_cast<uint64_t>(params_.prefill_projection_arithmetic));
        if(params_.hc_residual_down) {
            mix(0x4843444f574e0001ULL);
            const auto& hc=*params_.hc_residual_down;
            mix(reinterpret_cast<std::uintptr_t>(hc.activated));mix(static_cast<uint64_t>(hc.buffer));
            if(hc.verifier_kernel_policy!=LocalGPUExpertKernelPolicy::Generic)
                mix(static_cast<uint64_t>(hc.verifier_kernel_policy));
            // This variant is immutable before/after arena materialization.
            // CaptureOnly preparation freezes exact native identity separately.
            // Its validation above throws on replacement, never mutates this
            // variant or asks the executor to recapture stale addresses.
        }
        if(params_.hc_down_output||params_.hc_prepublished_down) {
            const auto record=params_.hc_down_output?params_.hc_down_output->publication:params_.hc_prepublished_down;
            record->validatePrepared();mix(params_.hc_down_output?0x4843444f574e4550ULL:0x4843555052454144ULL);
            // Declaration identity stays stable across cold preparation; the
            // existing physical binding above independently seals exact code.
            mix(static_cast<std::uint64_t>(record->producerProgram()));
            mix(reinterpret_cast<std::uintptr_t>(record.get()));
            mix(reinterpret_cast<std::uintptr_t>(record->raw()));mix(reinterpret_cast<std::uintptr_t>(record->activated()));
            const auto rows=record->rows().captureIdentity();mix(reinterpret_cast<std::uintptr_t>(rows.count));
            mix(rows.physical_rows);mix(rows.count_capacity);mix(rows.first_physical_row);mix(rows.repeats_per_row);mix(rows.schema_version);
        }

        if(params_.hc_branch_norm_input)mix(reinterpret_cast<std::uintptr_t>(params_.hc_branch_norm_input.get()));
        if(params_.hc_short_k_read) {
            const auto& read=*params_.hc_short_k_read;mix(0x484353484f525401ULL);
            mix(reinterpret_cast<std::uintptr_t>(read.normalized));mix(static_cast<uint64_t>(read.normalized_buffer));
            mix(reinterpret_cast<std::uintptr_t>(read.mixed));mix(static_cast<uint64_t>(read.mixed_buffer));
        }
        if(params_.gated_norm) {
            const auto& norm=*params_.gated_norm;mix(0x47444e4e4f524d01ULL);
            mix(reinterpret_cast<std::uintptr_t>(norm.gate));mix(reinterpret_cast<std::uintptr_t>(norm.gamma));
            mix(static_cast<uint64_t>(norm.gate_buffer));mix(norm.parameters.norm_dim);mix(norm.parameters.gamma_period);
            mix(std::bit_cast<uint32_t>(norm.parameters.eps));mix(norm.parameters.subtract_one);
            mix(static_cast<uint64_t>(norm.parameters.activation));
        }
        if(params_.request_rows) {
            mix(2);mix(FloatingProjectionRows::requestRecordingIdentity(*params_.request_rows));
        } else {
            mix(params_.verifier_row_range ? 1 : 0);
            const auto rows=params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(params_.m));
            const auto row_identity = rows.captureIdentity();
            mix(reinterpret_cast<std::uintptr_t>(row_identity.count));
            mix(row_identity.count_capacity);
            mix(row_identity.first_physical_row);
            mix(row_identity.physical_rows);
            mix(row_identity.repeats_per_row);
            mix(row_identity.schema_version);
        }
        if (params_.prefill_live_rows)
        {
            const auto row_identity = params_.prefill_live_rows->captureIdentity();
            mix(0x50524546494c4c01ULL);
            mix(reinterpret_cast<std::uintptr_t>(row_identity.count));
            mix(row_identity.count_capacity);
            mix(row_identity.first_physical_row);
            mix(row_identity.physical_rows);
            mix(row_identity.repeats_per_row);
            mix(row_identity.schema_version);
        }
        return signature?signature:1;
    }

    void GEMMStage::clearCachedGemmStream()
    {
        if (cached_gemm_)
            cached_gemm_->clearGPUStreamBinding();
    }

    void GEMMStage::resetSessionState()
    {
        IComputeStage::resetSessionState();
        clearCachedGemmStream();
    }

    void GEMMStage::resetSessionStatePreservingCapturedReplay()
    {
        IComputeStage::resetSessionStatePreservingCapturedReplay();
        clearCachedGemmStream();
    }

    void GEMMStage::resetSessionStatePreservingLazyInitialization()
    {
        resetSessionStatePreservingCapturedReplay();
    }

    bool GEMMStage::validatePreparedWeights(std::string *error) const
    {
        if (!params_.B)
            return true;
        if (!params_.prepared_store || !params_.prepared_ref.has_value())
        {
            if (error) *error = "GEMMStage requires PreparedWeightStore and PreparedWeightRef";
            return false;
        }
        if (!params_.prepared_store->contains(params_.prepared_ref.value()))
        {
            if (error) *error = "GEMMStage PreparedWeightRef is not present in PreparedWeightStore";
            return false;
        }
        if(params_.request_rows&&!projection_row_work_) {
            try {
                auto *engine=resolvePreparedGemmForStage("counted floating validation",params_,!params_.output_range.empty());
                if(!engine)throw std::invalid_argument("Counted floating projection has no prepared engine");
                auto mode=engine->beginFloatingRequestRowsScope(*params_.request_rows);
            } catch(const std::exception &exception) {
                if(error)*error=exception.what();
                return false;
            }
        }
        return true;
    }

    void GEMMStage::initializeHCUpSubmissionIdentities()
    {
        const auto binding=params_.prepared_store && params_.prepared_ref
            ? params_.prepared_store->binding(*params_.prepared_ref) : std::nullopt;
        if(!binding || !isHyperConnectionUpProjection(binding->identity.role,binding->identity.canonical_name))
            return;
        if(!binding->immutable || !params_.B || binding->tensor!=params_.B ||
            params_.prepared_ref->device!=params_.device_id)
            throw std::invalid_argument("HC-up requires its exact immutable prepared source/device binding");
        const auto source_arithmetic=resolveQwen4ExpHCUpArithmetic(
            params_.quantized_operand_precision,tensorTypeName(params_.B->native_type()));
        const char *source_arithmetic_name=nullptr;
        switch(source_arithmetic)
        {
        case Qwen4ExpHCUpArithmetic::FloatingNative: source_arithmetic_name="floating_native";break;
        case Qwen4ExpHCUpArithmetic::QuantizedSingleQ8: source_arithmetic_name="quantized_single_q8";break;
        case Qwen4ExpHCUpArithmetic::QuantizedTwoTermQ8: source_arithmetic_name="quantized_two_term_q8";break;
        default: throw std::logic_error("Unknown HC-up source arithmetic observation");
        }
        for (size_t operation_index=0; operation_index<hc_submission_identities_.size(); ++operation_index)
        {
            const auto operation=static_cast<HCUpSubmissionOperation>(operation_index);
            const char *operation_name = nullptr;
            switch (operation)
            {
            case HCUpSubmissionOperation::Ordinary: operation_name = "ordinary"; break;
            case HCUpSubmissionOperation::DecodeEquivalent: operation_name = "decode_equivalent"; break;
            case HCUpSubmissionOperation::FusedSwiGLU: operation_name = "fused_swiglu"; break;
            case HCUpSubmissionOperation::ResidualCorrected: operation_name = "q8_residual_corrected"; break;
            default: throw std::logic_error("Unknown HC-up host submission operation");
            }
            // Read only immutable descriptor metadata. In particular, a counted GPU
            // row's pointed-to value is never sampled by host observability.
            const bool consumes_prefix = operation == HCUpSubmissionOperation::ResidualCorrected ||
                operation == HCUpSubmissionOperation::DecodeEquivalent;
            const auto rows = consumes_prefix
                ? params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(params_.m))
                : DeviceRowRange::fullyActive(params_.m);
            const auto identity = rows.captureIdentity();
            PerfStatsCollector::Tags tags{
                    {"canonical_name", binding->identity.canonical_name},
                    {"weight_role", "HyperConnectionProjection"}, {"source_format", tensorTypeName(params_.B->native_type())},
                    {"source_arithmetic",source_arithmetic_name},
                    {"operand_precision", source_arithmetic==Qwen4ExpHCUpArithmetic::FloatingNative ? "native_floating" :
                        std::string(quantizedActivationOperandPrecisionName(params_.quantized_operand_precision))},
                    {"operation", operation_name}, {"observation", "host_execute_or_capture"},
                    {"m", std::to_string(params_.m)}, {"n", std::to_string(params_.output_range.empty() ? params_.n : static_cast<int>(params_.output_range.size()))}, {"k", std::to_string(params_.k)},
                    {"row_binding", identity.count ? "counted_prefix" : "fully_active"},
                    {"count_owner",std::to_string(reinterpret_cast<uintptr_t>(identity.count))},
                    {"count_capacity", std::to_string(identity.count_capacity)},
                    {"first_physical_row", std::to_string(identity.first_physical_row)},
                    {"physical_rows", std::to_string(identity.physical_rows)},
                    {"row_schema_version", std::to_string(identity.schema_version)},
                    {"repeats_per_row", std::to_string(identity.repeats_per_row)},
                    {"verifier_requested", params_.force_decode_equivalent_verifier_prefill ? "true" : "false"}};
            if (operation==HCUpSubmissionOperation::DecodeEquivalent && params_.request_rows)
            {
                // Request-local holes are not a flattened prefix. Bind only
                // immutable request coordinates; never inspect live lengths.
                const auto &requests=*params_.request_rows;
                tags["row_binding"]=requests.lengthOwner() ? "request_counted_prefixes" : "request_fully_active";
                tags["length_owner"]=std::to_string(reinterpret_cast<uintptr_t>(requests.lengthOwner()));
                tags["requests"]=std::to_string(requests.requests());
                tags["rows_per_request"]=std::to_string(requests.rowsPerRequest());
                tags["physical_rows"]=std::to_string(requests.physicalRows());
                for(const auto *prefix_only : {"count_owner","count_capacity","first_physical_row","row_schema_version","repeats_per_row"})
                    tags.erase(prefix_only);
            }
            hc_submission_identities_[operation_index].emplace(PerfStatsCollector::bindCounter(
                "kernel", "hc_up_projection_submissions", "submission", params_.device_id.toString(),std::move(tags)));
        }
    }

    void GEMMStage::recordHCUpSubmission(int columns, HCUpSubmissionOperation operation)
    {
        // Non-HC execution does not even inspect collection policy or the team.
        if (!hc_submission_identities_[0]) return;
        if ((params_.device_id.is_cpu() && omp_in_parallel() && omp_get_thread_num()!=0) ||
            !PerfStatsCollector::isDomainEnabled("kernel"))
            return;
        const auto index=static_cast<size_t>(operation);
        if(index>=hc_submission_identities_.size())
            throw std::logic_error("Unknown HC-up host submission operation");
        if(!hc_submission_identities_[index]) return;
        const int bound_columns=params_.output_range.empty() ? params_.n : static_cast<int>(params_.output_range.size());
        if(columns!=bound_columns)
            throw std::logic_error("HC-up submission changed its bound output geometry");
        PerfStatsCollector::addCounter(*hc_submission_identities_[index]);
    }

    void GEMMStage::initializeGDNOutputResidualSubmissionIdentity()
    {
        if (params_.quantized_operand_precision != QuantizedActivationOperandPrecision::TwoTermQ8)
            return;
        const auto binding = params_.prepared_store && params_.prepared_ref
            ? params_.prepared_store->binding(*params_.prepared_ref) : std::nullopt;
        // Reuse the canonical role/name selector. The stage already owns the
        // selected TwoTerm policy; this observation does not resolve a default.
        if (!binding || Qwen4ExpProjectionWorkspace::gdnOutputPrecision(
                params_.quantized_operand_precision, true, binding->identity.role,
                binding->identity.canonical_name) != QuantizedActivationOperandPrecision::TwoTermQ8)
            return;
        if (!binding->immutable || !params_.B || binding->tensor != params_.B ||
            params_.prepared_ref->device != params_.device_id)
            throw std::invalid_argument("GDN-output observation requires its exact immutable prepared source/device");
        const auto rows = params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(params_.m));
        const auto identity = rows.captureIdentity();
        PerfStatsCollector::Tags tags{
            {"canonical_name", binding->identity.canonical_name},
            {"weight_role", "GDNProjection"},
            {"source_format", tensorTypeName(params_.B->native_type())},
            {"operand_precision", "two_term_q8"},
            {"operation", "q8_residual_corrected"},
            {"observation", "host_execute_or_capture"},
            {"m", std::to_string(params_.m)},
            {"n", std::to_string(params_.output_range.empty() ? params_.n : static_cast<int>(params_.output_range.size()))},
            {"k", std::to_string(params_.k)},
            {"row_binding", identity.count ? "counted_prefix" : "fully_active"},
            {"count_owner", std::to_string(reinterpret_cast<uintptr_t>(identity.count))},
            {"count_capacity", std::to_string(identity.count_capacity)},
            {"first_physical_row", std::to_string(identity.first_physical_row)},
            {"physical_rows", std::to_string(identity.physical_rows)},
            {"row_schema_version", std::to_string(identity.schema_version)},
            {"repeats_per_row", std::to_string(identity.repeats_per_row)}};
        gdn_output_residual_submission_identity_.emplace(PerfStatsCollector::bindCounter(
            "kernel", "gdn_output_projection_submissions", "submission",
            params_.device_id.toString(), std::move(tags)));
    }

    void GEMMStage::recordGDNOutputResidualSubmission(int columns)
    {
        if (!gdn_output_residual_submission_identity_)
            return;
        if ((params_.device_id.is_cpu() && omp_in_parallel() && omp_get_thread_num() != 0) ||
            !PerfStatsCollector::isDomainEnabled("kernel"))
            return;
        const int bound_columns = params_.output_range.empty()
            ? params_.n : static_cast<int>(params_.output_range.size());
        if (columns != bound_columns)
            throw std::logic_error("GDN-output submission changed its prepared output geometry");
        PerfStatsCollector::addCounter(*gdn_output_residual_submission_identity_);
    }

    bool GEMMStage::execute(IDeviceContext *ctx)
    {
        if (llaminar::v2::inLexicalWorkshare() &&
            retained_cpu_state_ && retained_cpu_state_->ready)
        {
            if (retained_cpu_state_->kernel)
            {
                retained_cpu_state_->kernel->executeSingleRowInTeam(retained_cpu_state_->binding);
                if (omp_get_thread_num() == 0)
                {
                    if (retained_cpu_state_->binding.two_term)
                    {
                        recordHCUpSubmission(retained_cpu_state_->effective_n, HCUpSubmissionOperation::ResidualCorrected);
                        recordGDNOutputResidualSubmission(retained_cpu_state_->effective_n);
                    }
                    else
                    {
                        recordHCUpSubmission(retained_cpu_state_->effective_n, HCUpSubmissionOperation::Ordinary);
                    }
                }
                return true;
            }
            if (retained_cpu_state_->floating_kernel)
            {
                const bool ok = retained_cpu_state_->floating_kernel->multiply_tensor(
                    retained_cpu_state_->floating_a,
                    retained_cpu_state_->floating_c,
                    1,
                    retained_cpu_state_->effective_n,
                    params_.k,
                    retained_cpu_state_->floating_transpose_b,
                    1.0f,
                    0.0f,
                    nullptr,
                    nullptr,
                    -1,
                    nullptr,
                    0);
                if (ok && omp_get_thread_num() == 0)
                {
                    recordHCUpSubmission(retained_cpu_state_->effective_n, HCUpSubmissionOperation::Ordinary);
                }
                return ok;
            }
            if (retained_cpu_state_->generic_kernel)
            {
                auto *gemm = retained_cpu_state_->generic_kernel;
                const auto *a_base = retained_cpu_state_->generic_a;
                auto *c_base = retained_cpu_state_->generic_c;
                const int eff_n = retained_cpu_state_->effective_n;
                if (retained_cpu_state_->generic_two_term)
                {
                    const auto rows = params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(params_.m));
                    if (params_.hc_residual_down)
                    {
                        const HCResidualDownInput input{
                            *a_base, *params_.hc_residual_down->activated, std::nullopt, nullptr};
                        gemm->multiply_q8_residual_corrected(input, c_base, rows, eff_n, params_.k, getWorkspace());
                    }
                    else
                    {
                        gemm->multiply_q8_residual_corrected(a_base, c_base, rows, eff_n, params_.k, getWorkspace());
                    }
                    if (omp_get_thread_num() == 0)
                    {
                        recordHCUpSubmission(eff_n, HCUpSubmissionOperation::ResidualCorrected);
                        recordGDNOutputResidualSubmission(eff_n);
                    }
                    return true;
                }
                bool ok = false;
                if (retained_cpu_state_->generic_verifier_de)
                {
                    auto grouped = gemm->beginVerifierDecodeEquivalentScope(params_.verifier_row_range);
                    std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                        {gemm, c_base, eff_n, nullptr, "gemm"}
                    };
                    ok = gemm->multiply_fused_verifier_rows_decode_equivalent(
                        a_base,
                        projections,
                        params_.m,
                        params_.k,
                        params_.mpi_ctx,
                        getWorkspace());
                }
                else
                {
                    ok = gemm->multiply_tensor(
                        a_base, c_base, params_.m, eff_n, params_.k,
                        retained_cpu_state_->floating_transpose_b, 1.0f, 0.0f,
                        nullptr, nullptr, -1, getWorkspace(), 0);
                }
                if (ok && omp_get_thread_num() == 0)
                {
                    recordHCUpSubmission(eff_n, retained_cpu_state_->generic_verifier_de
                        ? HCUpSubmissionOperation::DecodeEquivalent
                        : HCUpSubmissionOperation::Ordinary);
                }
                return ok;
            }
        }

        ScopedGemmContext gemm_ctx(params_.gemm_context);

        if (!ctx)
        {
            LOG_ERROR("[GEMMStage] Null device context");
            return false;
        }

        // Validate inputs
        if (!params_.A)
        {
            LOG_ERROR("[GEMMStage] Null input A");
            return false;
        }

        if (!params_.B || !params_.C)
        {
            LOG_ERROR("[GEMMStage] Invalid parameters: B=" << params_.B << " C=" << params_.C);
            return false;
        }

        if (params_.m <= 0 || params_.n <= 0 || params_.k <= 0)
        {
            LOG_ERROR("[GEMMStage] Invalid dimensions: m=" << params_.m
                                                           << " n=" << params_.n << " k=" << params_.k);
            return false;
        }

        std::optional<ProjectionRowWorkScope> original_row_work;
        if(projection_row_work_) {
            if(params_.device_id.is_gpu())projection_row_work_->requirePrepared(getWorkspace(),requireGPUStream());
            else projection_row_work_->requirePrepared(getWorkspace(),nullptr);
            projection_row_work_->requirePublishedInputs();
            original_row_work.emplace(projection_row_work_->work());
        }

        // === Stage Tracing (Task 3) ===
        traceInput("A", params_.A);
        traceInput("B", params_.B);

        // Check if this is a sliced (tensor-parallel) GEMM
        const bool is_sliced = !params_.output_range.empty();
        const int effective_n = is_sliced ? static_cast<int>(params_.output_range.size()) : params_.n;

        const auto *A_extent = requireTensorBase(params_.A, "input A");
        auto *C_extent = asTensorBase(params_.C, "output C");
        if (!validateMatrixExtent(A_extent, "A", params_.m, params_.k) ||
            !(params_.dense_output_root ? validateDenseCapacity(C_extent, "C", params_.m, effective_n)
                                        : validateMatrixExtent(C_extent, "C", params_.m, effective_n)))
        {
            return false;
        }
        if (params_.gate_input)
        {
            const auto *gate_extent = requireTensorBase(params_.gate_input, "gate input");
            if (!validateMatrixExtent(gate_extent, "gate_input", params_.m, params_.k))
                return false;
        }

        LOG_TRACE("[GEMMStage] Execute GEMM: " << params_.m << "x" << effective_n << "x" << params_.k
                                               << (is_sliced ? " (SLICED)" : "")
                                               << " weight ptr=" << static_cast<const void *>(params_.B)
                                               << " weight shape=[" << (params_.B ? params_.B->shape()[0] : 0) << ","
                                               << (params_.B ? params_.B->shape()[1] : 0) << "]"
                                               << " input ptr=" << static_cast<const void *>(params_.A)
                                               << " input_type=" << params_.A->dtype_name()
                                               << " output_type=" << params_.C->dtype_name());

        // Debug: Log input values for Wo projection (weight shape [896, 448] or [896, 896])
        // Only log if input is FP32 (Q8_1 data() throws to prevent accidental dequantization)
        // NOTE: ONLY call data() when TRACE logging is actually enabled - it triggers D2H transfer!
#if 0 // DISABLED: calling data() triggers expensive D2H transfer even if LOG_TRACE doesn't print
        if (params_.B && params_.B->shape()[0] == 896 && (params_.B->shape()[1] == 448 || params_.B->shape()[1] == 896))
        {
            if (std::string(params_.A->dtype_name()) == "FP32")
            {
                const float *input_data = params_.A->data();
                if (input_data)
                {
                    LOG_TRACE("[GEMMStage] Wo input[0:8]=" << std::setprecision(10)
                                                           << input_data[0] << "," << input_data[1] << "," << input_data[2] << "," << input_data[3] << ","
                                                           << input_data[4] << "," << input_data[5] << "," << input_data[6] << "," << input_data[7]
                                                           << " weight_k=" << params_.B->shape()[1]);
                }
            }
        }
#endif

        // Cast weights to TensorBase for diagnostics and tensor-aware kernel calls.
        auto *B_base = requireTensorBase(params_.B, "weight B");
        const bool effective_transpose_B =
            effectiveTransposeBForWeight(B_base, effective_n, params_.k, params_.transpose_B);

        // Get kernel — use stage-level cache to avoid store lookup per call.
        llaminar2::ITensorGemm *gemm = nullptr;

        if (cache_resolved_)
        {
            // Fast path: reuse previously-resolved kernel (no mutex)
            gemm = cached_gemm_;
        }
        else
        {
            gemm = resolvePreparedGemmForStage("GEMMStage", params_, is_sliced);
            if (!gemm)
                return false;
            cached_gemm_ = gemm;
            cache_resolved_ = true;
            if (is_sliced)
            {
                LOG_TRACE("[GEMMStage] Using prepared sliced kernel for rows [" << params_.output_range.start
                                                                                << ", " << params_.output_range.end << ")");
            }
        }

        if (!gemm)
        {
            LOG_ERROR("[GEMMStage] Failed to get GEMM kernel for weight tensor");
            return false;
        }


        if(params_.gated_norm) {
            requireGatedNormBinding();bindStageStream(gemm);
            const auto& norm=*params_.gated_norm;
            const int* livePtr = params_.prefill_live_rows ? params_.prefill_live_rows->countOwner() : nullptr;
            const bool success=gemm->multiply_gated_rmsnorm_single_q8(
                {*const_cast<TensorBase*>(A_extent),*requireTensorBase(norm.gate,"gated norm gate"),
                 *requireTensorBase(norm.gamma,"gated norm gamma"),norm.parameters,params_.m,livePtr},
                C_extent,effective_n,params_.k,getWorkspace());
            if(success) {
                publishStageOutput(const_cast<TensorBase*>(A_extent));publishStageOutput(C_extent);
                traceOutput("normalized",params_.A);traceOutput("C",params_.C);
            }
            return success;
        }

        if(params_.hc_branch_norm_input||params_.hc_down_output) {
            if(params_.hc_branch_norm_input)requireHCDownInputSource();
            if(params_.hc_down_output)requireHCNativePublicationBinding();
            bindStageStream(gemm);
            std::optional<ITensorGemm::PrefillLiveRowsScope> prefill_scope;
            if (params_.prefill_live_rows)
                prefill_scope.emplace(*params_.prefill_live_rows);
            const auto* publication=params_.hc_down_output?params_.hc_down_output->publication.get():nullptr;
            const bool success=gemm->multiply_hc_down_projection({*A_extent,params_.hc_branch_norm_input.get()},
                C_extent,effective_n,params_.k,getWorkspace(),publication);
            if(success){publishStageOutput(C_extent);if(publication&&publication->activated()!=C_extent)publishStageOutput(publication->activated());}
            return success;
        }

        if(params_.quantized_operand_precision==QuantizedActivationOperandPrecision::TwoTermQ8) {
            if(params_.gate_input||params_.bias_tensor||params_.bias||params_.alpha!=1.f||params_.beta!=0.f)
                throw std::logic_error("Two-term Q8 projection requires plain alpha1,beta0 without gate/bias epilogues");
            bindStageStream(gemm);
            const auto rows=params_.verifier_row_range.value_or(DeviceRowRange::fullyActive(params_.m));
            if(params_.hc_residual_down) {
                auto* activated=params_.hc_residual_down->activated;
                if(params_.device_id.is_gpu()) {
                    requireHCNativePublicationBinding();
                    if(requireGPUStream()!=hc_native_binding_->stream)
                        throw std::logic_error("HC execute changed its prepared recording stream");
                }
                std::optional<HCResidualShortKReadOutput> read;
                if(params_.hc_short_k_read)read.emplace(HCResidualShortKReadOutput{
                    *params_.hc_short_k_read->normalized,*params_.hc_short_k_read->mixed});
                const HCResidualDownInput input{*A_extent,*activated,read,params_.hc_prepublished_down};
                const auto verifier_policy=params_.hc_residual_down->verifier_kernel_policy;
                if(verifier_policy==LocalGPUExpertKernelPolicy::Generic)
                    gemm->multiply_q8_residual_corrected(input,C_extent,rows,effective_n,params_.k,getWorkspace());
                else {
#ifdef HAVE_ROCM
                    auto* native=dynamic_cast<rocm::ROCmQuantisedGemmKernel*>(gemm);
                    if(!params_.device_id.is_rocm()||!native)
                        throw std::logic_error("Qualified grouped HC-up lost its original ROCm GEMM owner");
                    native->multiplyHCResidualDownWithPolicy(verifier_policy,input,C_extent,rows,effective_n,params_.k,getWorkspace());
#else
                    throw std::logic_error("Qualified grouped HC-up requires ROCm compilation");
#endif
                }
                if(!params_.hc_prepublished_down)publishStageOutput(activated);
                traceOutput("HC_activated",activated);
                if(params_.hc_short_k_read) {
                    publishStageOutput(params_.hc_short_k_read->mixed);
                    traceOutput("HC_mixed",params_.hc_short_k_read->mixed);
                }
            } else gemm->multiply_q8_residual_corrected(A_extent,C_extent,rows,effective_n,params_.k,getWorkspace());
            publishStageOutput(C_extent);
            recordHCUpSubmission(effective_n, HCUpSubmissionOperation::ResidualCorrected);
            recordGDNOutputResidualSubmission(effective_n);
            traceOutput("C",params_.C);
            return true;
        }

        // Thread GPU stream for graph capture
        bindStageStream(gemm);

        LOG_TRACE("[GEMMStage] Got kernel ptr=" << static_cast<const void *>(gemm)
                                                << " for weight ITensor*=" << static_cast<const void *>(params_.B)
                                                << " TensorBase*=" << static_cast<const void *>(B_base));

        const bool originalEncodingHead = params_.prefill_projection_arithmetic ==
            PrefillProjectionArithmetic::MInvariantDecodeOperands;
        if (originalEncodingHead || params_.request_rows || (params_.force_decode_equivalent_verifier_prefill &&
            (params_.m > 1 || params_.verifier_row_range.has_value())))
        {
            auto *A_base = requireTensorBase(params_.A, "input A");
            auto *C_base = asTensorBase(params_.C, "output C");
            const bool success = executeGroupedDecodeEquivalentProjection(A_base, C_base, gemm, effective_n);
            if (success && !originalEncodingHead) recordHCUpSubmission(effective_n, HCUpSubmissionOperation::DecodeEquivalent);
            return success;
        }

        // Ordinary prefill: honor the device-resident live prefix on padded buckets.
        std::optional<ITensorGemm::PrefillLiveRowsScope> prefill_live_rows_scope;
        if (params_.prefill_live_rows.has_value() && params_.m > 1 && params_.device_id.is_gpu())
        {
            prefill_live_rows_scope.emplace(*params_.prefill_live_rows);
        }
        // Typed operator policy: chunk-size-invariant fixed-order FP32 arithmetic.
        std::optional<PrefillMInvariantScope> prefill_m_invariant_scope;
        if (params_.prefill_projection_arithmetic ==
            PrefillProjectionArithmetic::MInvariantFixedOrder)
        {
            prefill_m_invariant_scope.emplace();
            // Proof-of-path: the fixed-order body may only be selected while
            // this typed scope is active. The counter is emitted once per
            // host-side execute/capture submission with the actual geometry so
            // qualifications can assert the M-invariant branch ran.
            if (PerfStatsCollector::isDomainEnabled("kernel"))
            {
                PerfStatsCollector::addCounter(
                    "kernel",
                    "cuda_fp32_m_invariant_fixed_order_prefill_calls",
                    1.0,
                    "gemm",
                    "cuda:" + std::to_string(params_.device_id.ordinal),
                    PerfStatsCollector::Tags{
                        {"m", std::to_string(params_.m)},
                        {"n", std::to_string(params_.n)},
                        {"k", std::to_string(params_.k)},
                        {"policy", "m_invariant_fixed_order"}});
            }
        }

        // Fused SwiGLU + GEMM: output = W @ (silu(gate) * up)
        // Both CPU and GPU kernels implement multiply_tensor_with_fused_swiglu().
        if (params_.gate_input)
        {
            auto *gate_base = requireTensorBase(params_.gate_input, "gate input");
            auto *A_base_up = requireTensorBase(params_.A, "input A (up)");
            auto *C_base = asTensorBase(params_.C, "output C");

            if (!gemm->multiply_tensor_with_fused_swiglu(
                    gate_base, A_base_up, C_base,
                    params_.m, effective_n, params_.k,
                    params_.alpha, params_.beta,
                    getWorkspace()))
            {
                LOG_ERROR("[GEMMStage] Required fused SwiGLU+GEMM contract failed; "
                          "separate activation/GEMM replay is forbidden");
                return false;
            }

            publishStageOutput(C_base);
            recordHCUpSubmission(effective_n, HCUpSubmissionOperation::FusedSwiGLU);
            LOG_TRACE("[GEMMStage] Fused SwiGLU+GEMM completed via ITensorGemm");
            traceOutput("C", params_.C);
            return true;
        }

        // Primary path: use tensor-aware multiply_tensor for type-aware dispatch.
        // Works for CPU (NativeQuantised, FloatingPointGemm) and GPU (CUDA/ROCm) kernels.
        {
            auto *A_base = requireTensorBase(params_.A, "input A");
            auto *C_base = asTensorBase(params_.C, "output C");

            LOG_TRACE("[GEMMStage] Using multiply_tensor for type-aware dispatch: "
                      << "input_type=" << params_.A->dtype_name()
                      << " output_type=" << params_.C->dtype_name());
            bool success = gemm->multiply_tensor(
                A_base, C_base,
                params_.m, effective_n, params_.k,
                effective_transpose_B,
                params_.alpha, params_.beta,
                typedProjectionBias(params_,effective_n),
                params_.mpi_ctx, params_.device_id.toKernelDeviceIndex(),
                getWorkspace());

            if (success)
            {
                publishStageOutput(C_base);
                recordHCUpSubmission(effective_n, HCUpSubmissionOperation::Ordinary);
                traceOutput("C", params_.C);
            }
            return success;
        }
    }

    bool GEMMStage::executeGroupedDecodeEquivalentProjection(
        const TensorBase *A_base,
        TensorBase *C_base,
        ITensorGemm *gemm,
        int effective_n)
    {
        if (!A_base || !C_base || !gemm)
            return false;
        if (params_.alpha != 1.0f || params_.beta != 0.0f)
        {
            LOG_ERROR("[GEMMStage] Grouped verifier GEMM supports alpha=1,beta=0 only; got alpha="
                      << params_.alpha << " beta=" << params_.beta);
            return false;
        }

        const bool is_gpu = params_.device_id.is_gpu();
        void *stream = gpuStream();
        if (is_gpu && !stream)
        {
            LOG_ERROR("[GEMMStage] Grouped verifier GPU GEMM requires an explicit stream");
            return false;
        }

        const auto *gate_base = params_.gate_input
                                    ? requireTensorBase(params_.gate_input, "gate input")
                                    : nullptr;
        if (params_.gate_input && !gate_base)
            return false;

        // Nested tensor adapters inherit this geometry while retaining their
        // backend-specific serial arithmetic policy. No device count is read here.
        const bool originalEncodingHead = params_.prefill_projection_arithmetic ==
            PrefillProjectionArithmetic::MInvariantDecodeOperands;
        auto groupedRows = projection_row_work_
            ? gemm->beginVerifierDecodeEquivalentScope(std::nullopt)
            : params_.request_rows ? gemm->beginFloatingRequestRowsScope(*params_.request_rows)
            : gemm->beginVerifierDecodeEquivalentScope(originalEncodingHead ? params_.prefill_live_rows : params_.verifier_row_range);
        bool success = false;
        if (params_.gate_input)
        {
            success = gemm->multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                gate_base,
                A_base,
                C_base,
                params_.m,
                effective_n,
                params_.k,
                params_.alpha,
                params_.beta,
                getWorkspace());
        }
        else
        {
            std::vector<ITensorGemm::TensorProjectionDesc> projections = {
                {gemm, C_base, effective_n, typedProjectionBias(params_,effective_n), "gemm"}};
            success = gemm->multiply_fused_verifier_rows_decode_equivalent(
                A_base,
                projections,
                params_.m,
                params_.k,
                params_.mpi_ctx,
                getWorkspace());
        }

        if (!success)
        {
            LOG_ERROR("[GEMMStage] Grouped decode-equivalent verifier GEMM failed"
                      << " device=" << params_.device_id.to_string()
                      << " swiglu=" << (params_.gate_input ? "1" : "0")
                      << " m=" << params_.m
                      << " n=" << effective_n
                      << " k=" << params_.k);
            return false;
        }

        if (is_gpu)
            gpuExecution().publish(C_base);
        PerfStatsCollector::addCounter(
            originalEncodingHead ? "kernel" : "mtp",
            originalEncodingHead ? "gemm_original_encoding_m_invariant_rows" : "gemm_grouped_decode_equivalent_verifier_prefill_rows",
            static_cast<double>(params_.m),
            {},
            params_.device_id.to_string(),
            {{"stage", "GEMM"},
             {"swiglu", params_.gate_input ? "1" : "0"},
             {"route", "grouped"}});
        traceOutput("C", params_.C);
        return true;
    }

    size_t GEMMStage::estimatedFlops() const
    {
        // GEMM: 2 * M * N * K (multiply + add)
        return static_cast<size_t>(2) * params_.m * params_.n * params_.k;
    }

    size_t GEMMStage::estimatedMemoryBytes() const
    {
        // A: m * k reads, B: k * n reads, C: m * n writes (+ reads if beta != 0)
        const size_t a_bytes = static_cast<size_t>(params_.m) * params_.k * sizeof(float);
        const size_t c_bytes = static_cast<size_t>(params_.m) * params_.n * sizeof(float);
        const size_t b_bytes = estimatedWeightMatrixBytes(
            params_.B, static_cast<size_t>(params_.n), static_cast<size_t>(params_.k));
        return a_bytes + b_bytes + c_bytes;
    }

    bool GEMMStage::supportsBackend(ComputeBackendType backend) const
    {
        // Unified GEMMStage supports all backends via KernelFactory dispatch
        // KernelFactory will select the appropriate kernel based on tensor device affinity
        switch (backend)
        {
        case ComputeBackendType::CPU:
            return true;
        case ComputeBackendType::GPU_CUDA:
#ifdef HAVE_CUDA
            return true; // KernelFactory can create CUDA kernels
#else
            return false;
#endif
        case ComputeBackendType::GPU_ROCM:
#ifdef HAVE_ROCM
            return true; // KernelFactory can create ROCm kernels
#else
            return false;
#endif
        case ComputeBackendType::GPU_VULKAN:
        case ComputeBackendType::GPU_METAL:
            return false; // Not yet implemented
        default:
            return false;
        }
    }

    StageDumpInfo GEMMStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;

        // Input A: activation tensor
        if (params_.A)
        {
            info.addInput("A", params_.A, params_.m, params_.k);
        }

        // Weight tensor B
        info.addWeight("B", params_.B);

        // Output C
        if (params_.C)
        {
            info.addOutput("C", params_.C, params_.m, params_.n);
        }

        if(projection_row_work_) {
            // Diagnostic consumers borrow the exact prepared work. They cannot
            // prepare storage, repair stale ownership or observe unused rows.
            projection_row_work_->requirePrepared(getWorkspace(),hasGPUStream()?requireGPUStream():projection_row_work_->recordingStream());
            SnapshotAuthoredTokenRows authored{projection_row_work_->work(),{},projection_row_work_->table()};
            const auto identity=authored.work.captureIdentity();
            const auto &sources=projection_row_work_->declaration().sources;
            for(std::size_t request=0;request<sources.size();++request) {
                const auto &source=sources[request];
                SnapshotProjectionPublicationBinding publication{
                    {source.tensor,source.frontierByteOffset},{source.tensor,source.liveByteOffset},{}};
                if(identity.inherited_counts)
                    publication.inheritedLive=SnapshotNativeInt32Borrow{params_.device_id,identity.inherited_counts,
                        (sources.size()-1)*std::size_t(identity.inherited_count_stride)+1,
                        request*std::size_t(identity.inherited_count_stride)};
                authored.publications.push_back(publication);
            }
            info.inputs.front().semantic_extent=authored;
            info.outputs.front().semantic_extent=std::move(authored);
        }

        // Bias is immutable model state, not a per-execution activation. Prefer
        // the typed tensor so device-only prepared ownership remains visible.
        if (params_.bias_tensor)
        {
            info.addWeight("bias", params_.bias_tensor);
        }
        else if (params_.bias)
        {
            info.addRawWeight(
                "bias",
                params_.bias,
                static_cast<size_t>(params_.n) * sizeof(float),
                /*rows=*/1,
                static_cast<size_t>(params_.n),
                "FP32");
        }
        if (params_.gate_input)
        {
            // Gate and up are multiplied before projection: both reduce over
            // K. N is only the output width and may be smaller or larger.
            info.addInput("gate_input", params_.gate_input, params_.m, params_.k);
        }

        if(params_.gated_norm) {
            info.addInput("gated_norm_gate",params_.gated_norm->gate,params_.m,params_.k);
            info.addWeight("gated_norm_gamma",params_.gated_norm->gamma);
            info.addOutput("normalized",params_.A,params_.m,params_.k);
        }
        if(params_.hc_down_output)info.addOutput("HC_reducer_activated",params_.hc_down_output->publication->activated(),params_.m,params_.n);
        if(params_.hc_residual_down) {
            if(params_.hc_prepublished_down)info.addInput("HC_activated",params_.hc_residual_down->activated,params_.m,params_.k);
            else info.addOutput("HC_activated",params_.hc_residual_down->activated,params_.m,params_.k);
        }
        if(params_.hc_short_k_read) {
            info.addInput("HC_normalized",params_.hc_short_k_read->normalized,params_.m,params_.n);
            info.addOutput("HC_mixed",params_.hc_short_k_read->mixed,params_.m,params_.n/4);
        }
        // Scalar params
        info.addScalarInt("m", params_.m);
        info.addScalarInt("n", params_.n);
        info.addScalarInt("k", params_.k);
        info.addScalar("alpha", params_.alpha);
        info.addScalar("beta", params_.beta);
        info.addScalarBool("transpose_B", params_.transpose_B);
        info.addScalarBool("do_swiglu", params_.do_swiglu);
        info.addScalarInt("quantized_operand_precision",static_cast<int>(params_.quantized_operand_precision));
        info.addScalarInt("device_id", params_.device_id.toKernelDeviceIndex());

        return info;
    }

    StageBufferRequirements GEMMStage::getBufferRequirements() const
    {
        StageBufferRequirements reqs;

        if (!params_.A || !params_.B || !params_.C)
            return reqs; // Empty if tensors not set

        // Convert tensor type to buffer tensor type
        BufferTensorType a_type = toBufferTensorType(params_.A->native_type());
        BufferTensorType b_type = toBufferTensorType(params_.B->native_type());
        BufferTensorType c_type = toBufferTensorType(params_.C->native_type());

        // INPUT buffer (activations)
        reqs.addInput("A", {static_cast<size_t>(params_.m), static_cast<size_t>(params_.k)}, a_type);

        // WEIGHT buffer (read-only, may be quantized)
        reqs.addWeight("B", {static_cast<size_t>(params_.k), static_cast<size_t>(params_.n)}, b_type);

        // OUTPUT buffer
        reqs.addOutput("C", {static_cast<size_t>(params_.m), static_cast<size_t>(params_.n)}, c_type);

        if(params_.gated_norm) {
            reqs.addInput("gated_norm_gate",{static_cast<size_t>(params_.m),static_cast<size_t>(params_.k)},BufferTensorType::FP32);
            reqs.addWeight("gated_norm_gamma",{128u},BufferTensorType::FP32);
            reqs.addOutput("normalized",{static_cast<size_t>(params_.m),static_cast<size_t>(params_.k)},BufferTensorType::FP32);
        }
        if(params_.hc_down_output)reqs.addOutput("HC_reducer_activated",{static_cast<size_t>(params_.m),static_cast<size_t>(params_.n)},BufferTensorType::FP32);
        if(params_.hc_residual_down) {
            const auto shape=std::vector<size_t>{static_cast<size_t>(params_.m),static_cast<size_t>(params_.k)};
            if(params_.hc_prepublished_down)reqs.addInput("HC_activated",shape,BufferTensorType::FP32);
            else reqs.addOutput("HC_activated",shape,BufferTensorType::FP32);
        }
        if(params_.hc_short_k_read) {
            reqs.addInput("HC_normalized",{static_cast<size_t>(params_.m),static_cast<size_t>(params_.n)},BufferTensorType::FP32);
            reqs.addOutput("HC_mixed",{static_cast<size_t>(params_.m),static_cast<size_t>(params_.n/4)},BufferTensorType::FP32);
        }
        // Metadata-only admission: do not fetch bias values while computing the BOM.
        if (params_.bias_tensor || params_.bias)
        {
            reqs.addWeight("bias", {static_cast<size_t>(params_.n)}, BufferTensorType::FP32);
        }

        // Optional gate_input for SwiGLU fusion
        if (params_.gate_input)
        {
            BufferTensorType gate_type = toBufferTensorType(params_.gate_input->native_type());
            reqs.addInput("gate_input", {static_cast<size_t>(params_.m), static_cast<size_t>(params_.k)}, gate_type);
        }

        return reqs;
    }

    // =============================================================================
    // IWorkspaceConsumerStage Implementation
    // =============================================================================

    void GEMMStage::bindWorkspace(DeviceWorkspaceManager *workspace)
    {
        if(params_.hc_branch_norm_input&&workspace)params_.hc_branch_norm_input->bindConsumerWorkspace(workspace);
        if(gated_norm_binding_&&workspace) {
            if(workspace!=getWorkspace())throw std::logic_error("Gated-norm capture cannot replace its original workspace owner");
            requireGatedNormBinding();
        }
        IWorkspaceConsumerStage::bindWorkspace(workspace);
        if(projection_row_work_&&params_.device_id.is_cpu())
            projection_row_work_->prepare(workspace,nullptr);
    }

    IWorkspaceConsumer *GEMMStage::getKernelAsWorkspaceConsumer()
    {
        if (!params_.B)
        {
            LOG_WARN("[GEMMStage::getKernelAsWorkspaceConsumer] Weight tensor B not set");
            return nullptr;
        }

        auto *B_base = dynamic_cast<TensorBase *>(const_cast<ITensor *>(params_.B));
        if (!B_base)
        {
            LOG_WARN("[GEMMStage::getKernelAsWorkspaceConsumer] Weight tensor B is not TensorBase");
            return nullptr;
        }

        const bool is_sliced = !params_.output_range.empty();
        ITensorGemm *gemm = resolvePreparedGemmForStage(
            "GEMMStage::getKernelAsWorkspaceConsumer", params_, is_sliced);

        return dynamic_cast<IWorkspaceConsumer *>(gemm);
    }

    StageBufferContract GEMMStage::bufferContract() const
    {
        if (!params_.a_buffer_id || !params_.c_buffer_id)
            return {};

        auto contract = StageBufferContract::build();
        if(params_.gated_norm) {
            contract.addPreallocatedInOut(*params_.a_buffer_id);
            contract.addInput(params_.gated_norm->gate_buffer);
            contract.addWeight(const_cast<ITensor*>(params_.gated_norm->gamma));
        }
        else if(params_.hc_prepublished_down) {
            contract.addInput(*params_.a_buffer_id);
            if(params_.hc_residual_down->buffer!=*params_.a_buffer_id)contract.addInput(params_.hc_residual_down->buffer);
        }
        else if(params_.hc_residual_down&&params_.hc_residual_down->buffer==*params_.a_buffer_id)
            contract.addPreallocatedInOut(*params_.a_buffer_id);
        else {
            contract.addInput(*params_.a_buffer_id);
            if(params_.hc_residual_down)contract.addOutput(params_.hc_residual_down->buffer);
        }
        if (params_.gate_input && params_.gate_buffer_id)
            contract.addInput(*params_.gate_buffer_id);
        if(params_.hc_down_output&&params_.hc_down_output->activated_buffer!=*params_.c_buffer_id)contract.addOutput(params_.hc_down_output->activated_buffer);
        if(params_.hc_short_k_read) {
            contract.addInput(params_.hc_short_k_read->normalized_buffer);
            contract.addOutput(params_.hc_short_k_read->mixed_buffer);
        }
        contract.addOutput(*params_.c_buffer_id);
        if(projection_row_work_)for(const auto &source:projection_row_work_->declaration().sources)
            contract.addInput(source.buffer);
        // GEMM consumes the PreparedWeightStore-owned representation, never the
        // source tensor's raw device pointer.
        if (params_.B)
        {
            contract.addPreparedWeight(
                const_cast<ITensor *>(params_.B),
                params_.prepared_store,
                params_.prepared_ref.value_or(PreparedWeightRef{}));
        }
        if (params_.bias_tensor)
            contract.addWeight(const_cast<ITensor *>(static_cast<const ITensor *>(params_.bias_tensor)));
        return contract;
    }

} // namespace llaminar2
