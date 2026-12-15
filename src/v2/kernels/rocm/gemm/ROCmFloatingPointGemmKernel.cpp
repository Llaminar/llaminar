/**
 * @file ROCmFloatingPointGemmKernel.cpp
 * @brief Captured floating projections with typed half operands and fixed verifier arithmetic
 *
 * This is the C++ adapter that wraps HipBLASGemmKernel. It implements the full
 * ITensorGemm interface and can be compiled with the regular C++ compiler
 * (not hipcc), avoiding MPI/TensorKernels.h compilation issues.
 *
 * **Design**: The adapter:
 * 1. Implements ITensorGemm (includes IMPIContext, etc.)
 * 2. Retains a submission view borrowing context-owned hipBLAS handles, so
 *    expert retirement never tears down a library or drains unrelated streams.
 * 3. Handles tensor type introspection in multiply_tensor()
 * Custom FP32/native16 consumers embed exact immutable addresses directly in
 * captured arguments; real BLAS/physical-half table consumers retain arena tables.
 * Explicit-operand (FP16RNE, strict FP32) ordinary multi-row prefill never uses
 * hipBLAS: it evaluates the fixed-K contract (ROCmFixedKProjectionLaunch.h) so
 * prompt rows are independent of prefill chunking and bucket size (#74).
 *
 * @author David Sanftenberg
 * @date January 2026
 *
 * Projection work admission is copied independently of arithmetic dispatch.
 * Borrowed original request intervals guard native operand/partial/output
 * accesses; physical matrix strides and each row's reduction order stay fixed.
 */

#include "kernels/common/ProjectionWorkLaunch.h"
#include "ROCmFloatingPointGemmKernel.h"
#include "kernels/rocm/gemm/ROCmFixedKProjectionLaunch.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "kernels/common/FloatingPointGemmWorkspaceABI.h"
#include "HipBLASGemmKernel.h"
#include "ROCmFloatingPointGemmWorkspaceContract.h"
#include "backends/ComputeBackend.h"   // DeviceManager
#include "backends/DeviceId.h"         // DeviceId for cache lookup
#include "kernels/rocm/ROCmKernelBase.h"
#include "tensors/Tensors.h"           // FP32Tensor, BF16Tensor, FP16Tensor
#include "tensors/KernelSnapshotInfo.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"
#include "utils/ROCmKernelProfiler.h"

#include <stdexcept>
#include <mutex>
#include <algorithm>
#include <atomic>
#include <type_traits>
#include <hip/hip_runtime.h>


// Established cast bridge also used by LocalTPContext; its complete row
// descriptor is copied into the captured HIP arguments, never read on the host.
extern "C" hipError_t rocmCastLiveFP32ToFP16(const float *, void *,
    llaminar2::DeviceRowRange, size_t, int, hipStream_t);

extern "C" bool rocmFp32_stage_batched_projection_pointers(
    const float **d_A_array,
    const float **d_B_array,
    float **d_C_array,
    const float *const *h_A_ptrs,
    const float *const *h_B_ptrs,
    float *const *h_C_ptrs,
    int batch_count,
    int device_id,
    void *stream);



namespace llaminar2
{
    namespace rocm
    {
        namespace
        {
            std::atomic<uint32_t> g_rocm_fp32_gemm_workspace_slice_counter{0};
            /**
             * @brief Seal already validated prepared bindings into typed native arguments.
             * @tparam Weight Original physical FP32 or native16 source word.
             * @param a Original persistent FP32 input addresses.
             * @param b Original prepared addresses; legacy table staging stores them opaquely.
             * @param c Original persistent FP32 output addresses.
             * @return Independent immutable value snapshot; no vector lifetime is borrowed.
             * @throws std::invalid_argument For incomplete cardinality/addresses.
             * @throws std::length_error For more than the canonical eight live entries.
             */
            template<class Weight>
            FixedFloatingProjectionGroup<Weight> capturedProjectionBindings(
                const std::vector<const float *> &a,const std::vector<const float *> &b,
                const std::vector<float *> &c)
            {
                if (a.empty() || a.size()!=b.size() || a.size()!=c.size())
                    throw std::invalid_argument("Custom floating projection binding cardinality differs");
                if (a.size()>floating_gemm_abi::kMaxBatchedProjections)
                    throw std::length_error("Custom floating projection binding exceeds capture ABI");
                auto group=FixedFloatingProjectionGroup<Weight>::single(
                    a[0],reinterpret_cast<const Weight *>(b[0]),c[0]);
                for (std::size_t i=1;i<a.size();++i)
                    group.append(a[i],reinterpret_cast<const Weight *>(b[i]),c[i]);
                return group;
            }

        }

        // =====================================================================
        // Constructor / Destructor
        // =====================================================================

        ROCmFloatingPointGemmKernel::ROCmFloatingPointGemmKernel(
            const TensorBase *weights,
            int rocm_device_id,
            Precision precision)
            : weights_(weights),
              d_weights_(nullptr),
              rocm_device_id_(rocm_device_id),
              precision_(precision),
              N_(0),
              K_(0),
              hipblas_kernel_(nullptr),
              slice_id_(g_rocm_fp32_gemm_workspace_slice_counter.fetch_add(1, std::memory_order_relaxed))
        {
            if (!weights)
            {
                throw std::runtime_error("[ROCmFloatingPointGemmKernel] Null weight tensor");
            }

            // Validate weight tensor type
            TensorType wt = weights->native_type();
            if (wt != TensorType::FP32 && wt != TensorType::FP16 && wt != TensorType::BF16)
            {
                throw std::runtime_error(
                    "[ROCmFloatingPointGemmKernel] Weight tensor must be FP32, FP16, or BF16, got: " +
                    std::to_string(static_cast<int>(wt)));
            }

            // Validate precision matches tensor type (or warn about emulation)
            if ((precision == Precision::FP32 && wt != TensorType::FP32) ||
                (precision == Precision::FP16 && wt != TensorType::FP16))
            {
                LOG_WARN("[ROCmFloatingPointGemmKernel] Precision mismatch: requested "
                         << static_cast<int>(precision) << " but tensor is "
                         << static_cast<int>(wt));
            }

            // Get dimensions
            N_ = weights->rows(); // Output features
            K_ = weights->cols(); // Input features

            // Get device pointer (weights must already be on GPU)
            d_weights_ = weights->gpu_data_ptr();
            if (!d_weights_)
            {
                throw std::runtime_error(
                    "[ROCmFloatingPointGemmKernel] Weight tensor must be on GPU (call ensureOnDevice() first)");
            }

            // The lightweight view owns only bindings; the context owns BLAS.
            DeviceId device = DeviceId::rocm(rocm_device_id_);
            hipblas_kernel_ = std::make_unique<HipBLASGemmKernel>(device);

            LOG_DEBUG("[ROCmFloatingPointGemmKernel] Created for " << N_ << "x" << K_
                                                                   << " weights on ROCm device " << rocm_device_id_
                                                                   << " (borrowing device-context hipBLAS handles)");
        }

        ROCmFloatingPointGemmKernel::ROCmFloatingPointGemmKernel(
            const void *d_weights,
            int N, int K,
            int rocm_device_id,
            Precision precision,
            std::shared_ptr<void> lifetime_owner,
            FloatingActivationOperandPrecision operand_precision)
            : weights_(nullptr),
              d_weights_(d_weights),
              rocm_device_id_(rocm_device_id),
              precision_(precision),
              operand_precision_(operand_precision),
              N_(static_cast<size_t>(N)),
              K_(static_cast<size_t>(K)),
              hipblas_kernel_(nullptr),
              lifetime_owner_(std::move(lifetime_owner)),
              slice_id_(g_rocm_fp32_gemm_workspace_slice_counter.fetch_add(1, std::memory_order_relaxed))
        {
            if (!d_weights)
            {
                throw std::runtime_error("[ROCmFloatingPointGemmKernel] Null device weight pointer");
            }

            if (operand_precision_ != FloatingActivationOperandPrecision::Native &&
                operand_precision_ != FloatingActivationOperandPrecision::FP32 &&
                operand_precision_ != FloatingActivationOperandPrecision::FP16RNE)
                throw std::invalid_argument("Unknown floating activation operand policy");
            if (operand_precision_ == FloatingActivationOperandPrecision::FP32 &&
                (precision_ != Precision::FP32 || N <= 0 || K <= 0))
                throw std::invalid_argument("Strict FP32 activation policy requires positive physical FP32 weight geometry");
            if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE &&
                (precision_ != Precision::FP16 || N <= 0 || K <= 0))
                throw std::invalid_argument("Half activation operands require positive physical FP16 weight geometry");

            // Moving this view later must not move or destroy the library.
            DeviceId device = DeviceId::rocm(rocm_device_id_);
            hipblas_kernel_ = std::make_unique<HipBLASGemmKernel>(device);

            LOG_TRACE("[ROCmFloatingPointGemmKernel] Created (raw ptr) for " << N_ << "x" << K_
                      << " weights on ROCm device " << rocm_device_id_
                      << " (borrowing device-context hipBLAS handles)");
        }

        ROCmFloatingPointGemmKernel::~ROCmFloatingPointGemmKernel()
        {
            d_batch_A_ptrs_ = nullptr;
            d_batch_B_ptrs_ = nullptr;
            d_batch_C_ptrs_ = nullptr;
        }

        bool ROCmFloatingPointGemmKernel::exportContiguousFloatingPointWeights(
            ContiguousFloatingPointWeightDescriptor &out) const
        {
            TensorType type = TensorType::FP32;
            std::size_t element_bytes = sizeof(float);
            switch (precision_)
            {
            case Precision::FP16:
                type = TensorType::FP16;
                element_bytes = sizeof(std::uint16_t);
                break;
            case Precision::BF16:
                type = TensorType::BF16;
                element_bytes = sizeof(std::uint16_t);
                break;
            case Precision::FP32:
                break;
            }
            out = {
                .data = d_weights_,
                .type = type,
                .n = static_cast<int>(N_),
                .k = static_cast<int>(K_),
                .bytes = N_ * K_ * element_bytes,
            };
            return out.valid();
        }

        ROCmFloatingPointGemmKernel::ROCmFloatingPointGemmKernel(ROCmFloatingPointGemmKernel &&other) noexcept
            : weights_(other.weights_),
              d_weights_(other.d_weights_),
              rocm_device_id_(other.rocm_device_id_),
              precision_(other.precision_),
              operand_precision_(other.operand_precision_),
              N_(other.N_),
              K_(other.K_),
              hipblas_kernel_(std::move(other.hipblas_kernel_)),
              lifetime_owner_(std::move(other.lifetime_owner_)),
              workspace_(other.workspace_),
              slice_id_(other.slice_id_),
              d_batch_A_ptrs_(other.d_batch_A_ptrs_),
              d_batch_B_ptrs_(other.d_batch_B_ptrs_),
              d_batch_C_ptrs_(other.d_batch_C_ptrs_)
        {
            other.weights_ = nullptr;
            other.d_weights_ = nullptr;
            other.d_batch_A_ptrs_ = nullptr;
            other.d_batch_B_ptrs_ = nullptr;
            other.d_batch_C_ptrs_ = nullptr;
            other.workspace_ = nullptr;
        }

        ROCmFloatingPointGemmKernel &ROCmFloatingPointGemmKernel::operator=(ROCmFloatingPointGemmKernel &&other) noexcept
        {
            if (this != &other)
            {
                weights_ = other.weights_;
                d_weights_ = other.d_weights_;
                rocm_device_id_ = other.rocm_device_id_;
                precision_ = other.precision_;
                operand_precision_ = other.operand_precision_;
                N_ = other.N_;
                K_ = other.K_;
                hipblas_kernel_ = std::move(other.hipblas_kernel_);

                other.weights_ = nullptr;
                other.d_weights_ = nullptr;

                workspace_ = other.workspace_;
                slice_id_ = other.slice_id_;
                d_batch_A_ptrs_ = other.d_batch_A_ptrs_;
                d_batch_B_ptrs_ = other.d_batch_B_ptrs_;
                d_batch_C_ptrs_ = other.d_batch_C_ptrs_;
                other.d_batch_A_ptrs_ = nullptr;
                other.d_batch_B_ptrs_ = nullptr;
                other.d_batch_C_ptrs_ = nullptr;
                other.workspace_ = nullptr;
            }
            return *this;
        }

        // =====================================================================
        // ITensorGemm interface - multiply_tensor() PRIMARY ENTRY POINT
        // =====================================================================

        bool ROCmFloatingPointGemmKernel::multiply_tensor(
            const TensorBase *A, TensorBase *C,
            bool transpose_B,
            float alpha, float beta,
            const TensorBase *bias,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/,
            DeviceWorkspaceManager *workspace,
            int activation_row_offset)
        {
            if (!A || !C)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Null input or output tensor");
                return false;
            }
            if (!gpu_stream_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] No explicit HIP stream is bound");
                return false;
            }

            // Get dimensions from tensors
            int m = static_cast<int>(A->rows());
            int n = static_cast<int>(N_);
            int k = static_cast<int>(K_);

            return multiply_tensor(A, C, m, n, k, transpose_B, alpha, beta, bias, nullptr, -1, workspace, activation_row_offset);
        }

        bool ROCmFloatingPointGemmKernel::multiply_tensor(
            const TensorBase *A, TensorBase *C,
            int m, int n, int k,
            bool transpose_B,
            float alpha, float beta,
            const TensorBase *bias,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/,
            DeviceWorkspaceManager *workspace,
            int activation_row_offset)
        {
            if (m > 0 && currentProjectionRowWork(m) && C && C->isMapped())
                throw std::invalid_argument("Decode projection work requires native unmapped output storage");

            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            if (!A || !C)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Null input or output tensor");
                return false;
            }
            if (!gpu_stream_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] No explicit HIP stream is bound");
                return false;
            }
            ROCM_KERNEL_PROFILE_SCOPE_STREAM(
                ROCmKernelType::GEMM_ROCBLAS,
                static_cast<hipStream_t>(gpu_stream_));

            // Public graph banks remain FP32. The explicit half operand mode
            // publishes a separate arena-owned A bank immediately before GEMM.
            if (A->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Only FP32 activations supported, got: "
                          << static_cast<int>(A->native_type()));
                return false;
            }

            if (C->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Only FP32 output supported, got: "
                          << static_cast<int>(C->native_type()));
                return false;
            }

            // Partition scopes cannot silently fall through to a different
            // arithmetic implementation when a caller supplies another epilogue.
            const bool fixed_columns = FloatingOutputPartitionScope::requiresFixedColumns(*this, n);
            if (fixed_columns && (!transpose_B || alpha != 1.f || beta != 0.f || bias))
                throw std::invalid_argument("Floating replicated output requires the fixed FP32 projection contract");

            // Get device pointers (caller must have data on GPU)
            const float *d_A = static_cast<const float *>(A->gpu_data_ptr());
            float *d_C = static_cast<float *>(C->gpu_data_ptr());

            if (!d_A || !d_C)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] A and C must be on GPU");
                return false;
            }

            if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
            {
                if (!transpose_B || bias || C->isMapped() ||
                    m <= 0 || n != static_cast<int>(N_) || k != static_cast<int>(K_) ||
                    activation_row_offset < 0 ||
                    A->numel() < (static_cast<size_t>(activation_row_offset) + static_cast<size_t>(m)) * static_cast<size_t>(k) ||
                    C->numel() < static_cast<size_t>(m) * static_cast<size_t>(n))
                    throw std::invalid_argument("Half operands require declared GDN projection geometry");
                auto *bank = workspace ? workspace : workspace_;
                const float *source = d_A + static_cast<size_t>(activation_row_offset) * k;
                if (m == 1 || VerifierKernelModeScope::active() || currentProjectionRowWork(m) || fixed_columns || VerifierKernelModeScope::rowsFor(m))
                {
                    if (alpha != 1.0f || beta != 0.0f)
                        throw std::invalid_argument("Fixed half projections require the declared unit epilogue");
                    return runFixedHalfProjection(source, d_C, m, n, k, bank);
                }
                if (alpha != 1.0f || beta != 0.0f)
                    throw std::invalid_argument("Fixed-K half projections require the declared unit epilogue");
                const auto *half_input = static_cast<const std::uint16_t *>(prepareFP16Operand(source, m, k, bank));
                return runFixedKGroup(FixedHalfProjectionGroup::single(half_input,
                    static_cast<const std::uint16_t *>(d_weights_), d_C, n), m, k, bank);
            }

            // Strict FP32 operands: ordinary multi-row prefill uses the fixed-K
            // contract; serial, verifier and fixed-column rows keep their trees.
            if (operand_precision_ == FloatingActivationOperandPrecision::FP32 && m > 1 &&
                !VerifierKernelModeScope::active() && !currentProjectionRowWork(m) && !fixed_columns &&
                !VerifierKernelModeScope::rowsFor(m))
            {
                if (!transpose_B || bias || C->isMapped() || alpha != 1.0f || beta != 0.0f ||
                    n != static_cast<int>(N_) || k != static_cast<int>(K_) || activation_row_offset < 0 ||
                    A->numel() < (static_cast<size_t>(activation_row_offset) + static_cast<size_t>(m)) * static_cast<size_t>(k) ||
                    C->numel() < static_cast<size_t>(m) * static_cast<size_t>(n))
                    throw std::invalid_argument("Strict FP32 operands require declared GDN projection geometry");
                return runFixedKGroup(FixedStrictFP32ProjectionGroup::single(
                    d_A + static_cast<size_t>(activation_row_offset) * k, static_cast<const float *>(d_weights_), d_C, n),
                    m, k, workspace ? workspace : workspace_);
            }

            // =================================================================
            // MAPPED OUTPUT REDIRECT: Detect host-mapped FP32 output memory.
            // Mapped memory (used for logits) causes PCIe-speed scattered writes
            // instead of HBM-speed writes. Redirect to HBM buffer, then bulk DMA.
            // =================================================================
            float *d_mapped_output = nullptr;
            if (C->isMapped())
            {
                const size_t needed = static_cast<size_t>(m) * n;
                const size_t needed_bytes = needed * sizeof(float);
                DeviceWorkspaceManager *effective_workspace = workspace ? workspace : workspace_;
                if (!validateROCmWorkspaceBinding(
                        effective_workspace,
                        rocm_device_id_,
                        "ROCmFloatingPointGemmKernel::multiply_tensor"))
                {
                    return false;
                }
                if (!effective_workspace->hasBuffer(GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT) ||
                    effective_workspace->getBufferSize(GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT) < needed_bytes)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Missing or undersized "
                              << "declared graph workspace buffer '"
                              << GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT
                              << "' for mapped-output redirect. required_bytes="
                              << needed_bytes);
                    return false;
                }
                d_mapped_output = d_C;
                d_C = static_cast<float *>(
                    effective_workspace->getBuffer(GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT));
                if (!d_C)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Mapped-output redirect workspace resolved to null");
                    return false;
                }
                static std::once_flag fp32gemm_mapped_once;
                std::call_once(fp32gemm_mapped_once, [&]()
                               { LOG_WARN("[ROCmFloatingPointGemmKernel] MAPPED REDIRECT: M=" << m << " N=" << n
                                                                                              << " mapped_ptr=" << d_mapped_output << " -> hbm=" << d_C
                                                                                              << " (" << (needed * 4 / 1024) << " KB)"); });
            }

            // Apply activation row offset
            if (activation_row_offset > 0)
            {
                d_A += static_cast<size_t>(activation_row_offset) * k;
            }

            // Extract bias pointer if provided
            const float *d_bias = nullptr;
            if (bias)
            {
                if (bias->native_type() != TensorType::FP32)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Bias must be FP32, got: "
                              << static_cast<int>(bias->native_type()));
                    return false;
                }
                d_bias = static_cast<const float *>(bias->gpu_data_ptr());
                if (!d_bias)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Bias tensor must be on GPU");
                    return false;
                }
            }

            /*
             * FP16/BF16 persistent floating weights still consume FP32 hidden
             * rows and produce FP32 projection outputs in the current graph
             * pipeline.  Runtime verifier rows must use the same fixed-order
             * device path as grouped publication; otherwise serial decode and
             * grouped MTP rows could diverge through different hipBLAS choices.
             */
            if (precision_ != Precision::FP32)
            {
                DeviceWorkspaceManager *effective_workspace = workspace ? workspace : workspace_;
                if (!transpose_B || alpha != 1.0f || beta != 0.0f || d_bias ||
                    m < 1 || n <= 0 || k <= 0 || !d_weights_ ||
                    !gpu_stream_ || !effective_workspace)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] FP32x16 verifier projection requires "
                              << "transpose_B, alpha=1, beta=0, no bias, M>=1, stream, and workspace"
                              << " M=" << m << " N=" << n << " K=" << k
                              << " precision=" << static_cast<int>(precision_)
                              << " stream=" << gpu_stream_
                              << " workspace=" << effective_workspace);
                    return false;
                }

                if (!validateROCmWorkspaceBinding(effective_workspace,rocm_device_id_,
                        "ROCmFloatingPointGemmKernel::custom_fp32x16_bindings"))
                    return false;
                const int weight_dtype = (precision_ == Precision::BF16) ? 1 : 0;
                const auto *live_rows = VerifierKernelModeScope::rowsFor(m)
                    ? VerifierKernelModeScope::rowsFor(m) : PrefillLiveRowsScope::rowsFor(m);
                bool success = rocmFp32x16_batched_projection(
                    FixedFP32x16ProjectionGroup::single(d_A,static_cast<const std::uint16_t *>(d_weights_),d_C),
                    m,
                    n,
                    k,
                    weight_dtype,
                    rocm_device_id_,
                    gpu_stream_,
                    live_rows);
                if (success && d_mapped_output)
                {
                    const hipError_t copy_status = hipMemcpyAsync(
                        d_mapped_output,
                        d_C,
                        static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float),
                        hipMemcpyDeviceToDevice,
                        static_cast<hipStream_t>(gpu_stream_));
                    if (copy_status != hipSuccess)
                    {
                        LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] FP32x16 mapped-output copy failed: "
                                  << hipGetErrorString(copy_status));
                        return false;
                    }
                }
                if (success && PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "rocm_fp32x16_single_verifier_projection_calls",
                        1.0,
                        "gemm",
                        "rocm:" + std::to_string(rocm_device_id_),
                        PerfStatsCollector::Tags{
                            {"dtype", precision_ == Precision::BF16 ? "bf16" : "fp16"},
                            {"m", std::to_string(m)},
                            {"n", std::to_string(n)},
                            {"k", std::to_string(k)},
                            {"route", "fixed_order_fp32x16_single_projection"}});
                }
                return success;
            }

            /*
             * Serial decode, mirrored heads, and narrow GDN projections use
             * the same fixed per-column tree as grouped verifier publication.
             * Physical N must never select a different K reduction for a
             * replicated vocabulary head or for its serial shard oracle.
             * If this explicit route is requested, missing stream/workspace is
             * a hard failure instead of a quiet hipBLAS detour.
             */
            DeviceWorkspaceManager *effective_workspace = workspace ? workspace : workspace_;
            const bool requires_small_n_projection =
                precision_ == Precision::FP32 &&
                !d_bias &&
                transpose_B &&
                alpha == 1.0f &&
                beta == 0.0f &&
                m > 0 &&
                n > 0 && (n <= 64 || m == 1 || fixed_columns) &&
                k > 0;

            const bool can_use_small_n_projection =
                requires_small_n_projection &&
                d_weights_ &&
                gpu_stream_ &&
                effective_workspace;

            if (can_use_small_n_projection)
            {
                if (!validateROCmWorkspaceBinding(effective_workspace,rocm_device_id_,
                        "ROCmFloatingPointGemmKernel::custom_fp32_bindings"))
                    return false;
                const auto *live_rows = VerifierKernelModeScope::rowsFor(m)
                    ? VerifierKernelModeScope::rowsFor(m) : PrefillLiveRowsScope::rowsFor(m);
                bool success = rocmFp32_small_n_batched_projection(
                    FixedFP32ProjectionGroup::single(d_A,static_cast<const float *>(d_weights_),d_C),
                    m,
                    n,
                    k,
                    rocm_device_id_,
                    gpu_stream_,
                    live_rows);
                if (!success)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Small-N FP32 single projection failed"
                              << " M=" << m << " N=" << n << " K=" << k);
                    return false;
                }

                if (d_mapped_output)
                {
                    hipError_t copy_status = hipMemcpyAsync(
                        d_mapped_output,
                        d_C,
                        static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float),
                        hipMemcpyDeviceToDevice,
                        static_cast<hipStream_t>(gpu_stream_));
                    if (copy_status != hipSuccess)
                    {
                        LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Small-N FP32 mapped-output copy failed: "
                                  << hipGetErrorString(copy_status));
                        return false;
                    }
                }

                if (PerfStatsCollector::isDomainEnabled("kernel"))
                {
                    PerfStatsCollector::addCounter(
                        "kernel",
                        "rocm_fp32_small_n_single_projection_calls",
                        1.0,
                        "gemm",
                        "rocm:" + std::to_string(rocm_device_id_),
                        PerfStatsCollector::Tags{
                            {"m", std::to_string(m)},
                            {"n", std::to_string(n)},
                            {"k", std::to_string(k)}});
                }
                return true;
            }
            if (requires_small_n_projection)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_tensor] Small-N FP32 projection requires "
                          << "an explicit stream, device weights, and declared batched pointer workspace"
                          << " M=" << m << " N=" << n << " K=" << k
                          << " stream=" << gpu_stream_
                          << " has_workspace=" << (effective_workspace != nullptr));
                return false;
            }

            // Use fused GEMM+bias when bias is provided, otherwise use regular GEMM
            hipblas_kernel_->bindWorkspace(effective_workspace);
            if (d_bias)
            {
                bool success = hipblas_kernel_->executeWithBiasOnStream(
                    ExplicitGPUStream{gpu_stream_},
                    d_A,                                    // d_A
                    static_cast<const float *>(d_weights_), // d_B
                    d_C,                                    // d_C
                    d_bias,                                 // d_bias
                    m, n, k,
                    false,       // transA = false
                    transpose_B, // transB
                    alpha, beta);
                // Bulk DMA from HBM redirect buffer to mapped output
                if (success && d_mapped_output)
                {
                    (void)hipMemcpyAsync(d_mapped_output, d_C,
                                   static_cast<size_t>(m) * n * sizeof(float),
                                   hipMemcpyDeviceToDevice,
                                   static_cast<hipStream_t>(gpu_stream_));
                }
                return success;
            }
            else
            {
                bool success = hipblas_kernel_->executeOnStream(
                    ExplicitGPUStream{gpu_stream_},
                    d_A,                                    // d_A
                    static_cast<const float *>(d_weights_), // d_B
                    d_C,                                    // d_C
                    m, n, k,
                    false,       // transA = false
                    transpose_B, // transB
                    alpha, beta);
                // Bulk DMA from HBM redirect buffer to mapped output
                if (success && d_mapped_output)
                {
                    (void)hipMemcpyAsync(d_mapped_output, d_C,
                                   static_cast<size_t>(m) * n * sizeof(float),
                                   hipMemcpyDeviceToDevice,
                                   static_cast<hipStream_t>(gpu_stream_));
                }
                return success;
            }
        }

        std::string ROCmFloatingPointGemmKernel::batchAPtrsBufferName() const
        {
            return GemmWorkspaceBuffers::ROCM_FP32_BATCH_A_PTRS;
        }

        std::string ROCmFloatingPointGemmKernel::batchBPtrsBufferName() const
        {
            return GemmWorkspaceBuffers::ROCM_FP32_BATCH_B_PTRS;
        }

        std::string ROCmFloatingPointGemmKernel::batchCPtrsBufferName() const
        {
            return GemmWorkspaceBuffers::ROCM_FP32_BATCH_C_PTRS;
        }

        bool ROCmFloatingPointGemmKernel::validateBatchedPointerWorkspace(
            DeviceWorkspaceManager *workspace,
            size_t required_count)
        {
            if (!validateROCmWorkspaceBinding(
                    workspace,
                    rocm_device_id_,
                    "ROCmFloatingPointGemmKernel::multiply_fused_tensor"))
            {
                return false;
            }

            const std::string a_name = batchAPtrsBufferName();
            const std::string b_name = batchBPtrsBufferName();
            const std::string c_name = batchCPtrsBufferName();
            const size_t required_bytes = required_count * sizeof(float *);
            if (!workspace->hasBuffer(a_name) || workspace->getBufferSize(a_name) < required_bytes ||
                !workspace->hasBuffer(b_name) || workspace->getBufferSize(b_name) < required_bytes ||
                !workspace->hasBuffer(c_name) || workspace->getBufferSize(c_name) < required_bytes)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] Missing or undersized "
                          << "workspace pointer-array buffers. required_count=" << required_count
                          << " A=" << a_name << " B=" << b_name << " C=" << c_name);
                return false;
            }

            d_batch_A_ptrs_ = static_cast<const float **>(workspace->getBuffer(a_name));
            d_batch_B_ptrs_ = static_cast<const float **>(workspace->getBuffer(b_name));
            d_batch_C_ptrs_ = static_cast<float **>(workspace->getBuffer(c_name));
            return d_batch_A_ptrs_ && d_batch_B_ptrs_ && d_batch_C_ptrs_;
        }

        bool ROCmFloatingPointGemmKernel::stageBatchedPointers(
            const std::vector<const float *> &a_ptrs,
            const std::vector<const float *> &b_ptrs,
            const std::vector<float *> &c_ptrs,
            DeviceWorkspaceManager *workspace)
        {
            const size_t count = a_ptrs.size();
            if (count == 0 || b_ptrs.size() != count || c_ptrs.size() != count)
                return false;
            if (count > floating_gemm_abi::kMaxBatchedProjections)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] Batched FP32 projection group exceeds workspace capacity: "
                          << count << " > "
                          << floating_gemm_abi::kMaxBatchedProjections);
                return false;
            }
            if (!validateBatchedPointerWorkspace(workspace, count))
                return false;

            if (!gpu_stream_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] Batched FP32 projection requires an explicit non-null ROCm stream");
                return false;
            }

            if (!rocmFp32_stage_batched_projection_pointers(
                    d_batch_A_ptrs_,
                    d_batch_B_ptrs_,
                    d_batch_C_ptrs_,
                    a_ptrs.data(),
                    b_ptrs.data(),
                    c_ptrs.data(),
                    static_cast<int>(count),
                    rocm_device_id_,
                    gpu_stream_))
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] Failed to stage batched FP32 projection pointers");
                return false;
            }
            return true;
        }

        bool ROCmFloatingPointGemmKernel::multiply_fused_tensor(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k,
            const IMPIContext *mpi_ctx,
            DeviceWorkspaceManager *workspace)
        {
            for (const auto &projection : projections)
                if (projection.original_output_slice)
                    throw std::invalid_argument("Floating fused original-output-slice arithmetic is not implemented; ordinary BLAS must not be replaced by verifier arithmetic");

            // Declarations are validated before work/arithmetic path selection.
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            if (!input || projections.empty())
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] Null input or empty projections");
                return false;
            }
            // The seed cannot reinterpret another engine's immutable operand
            // policy in either direction, including Native-seed direct calls.
            for (const auto &projection : projections)
                if (projection.kernel &&
                    projection.kernel->floatingActivationOperandPrecision() != operand_precision_)
                    throw std::invalid_argument("Floating projection group mixes activation operand policies");
            if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
            {
                const bool fixed = std::any_of(projections.begin(), projections.end(),
                    [](const auto &p) { return p.kernel &&
                        FloatingOutputPartitionScope::requiresFixedColumns(*p.kernel, p.n); });
                if (m == 1 || VerifierKernelModeScope::active() || currentProjectionRowWork(m) || fixed || VerifierKernelModeScope::rowsFor(m))
                    return multiply_fused_verifier_rows_decode_equivalent(input, projections, m, k, mpi_ctx, workspace);
                if (input->native_type() != TensorType::FP32 || m <= 0 || k != static_cast<int>(K_) ||
                    input->numel() < static_cast<size_t>(m) * static_cast<size_t>(k))
                    throw std::invalid_argument("Half-operand GDN group requires complete FP32 source rows");
                // Validate every consumer before submitting the shared producer.
                // The one stream orders all fixed-K reads before the next cast
                // reuses this stage-owned half-A publication.
                for (const auto &projection : projections)
                {
                    const auto *engine = dynamic_cast<ROCmFloatingPointGemmKernel *>(projection.kernel);
                    if (!engine || engine->operand_precision_ != operand_precision_ ||
                        engine->precision_ != Precision::FP16 || engine->gpu_stream_ != gpu_stream_ ||
                        engine->rocm_device_id_ != rocm_device_id_ ||
                        static_cast<int>(engine->K_) != k || projection.n != static_cast<int>(engine->N_) ||
                        !projection.output || projection.output->native_type() != TensorType::FP32 ||
                        projection.output->isMapped() || !projection.output->gpu_data_ptr() || projection.bias ||
                        input->current_device() != DeviceId::rocm(rocm_device_id_) ||
                        projection.output->current_device() != DeviceId::rocm(rocm_device_id_) ||
                        projection.output->numel() < static_cast<size_t>(m) * projection.n ||
                        FloatingOutputPartitionScope::requiresFixedColumns(*engine, projection.n))
                        throw std::invalid_argument("Half-operand GDN subgroup has incompatible policy, output or stream");
                }
                auto *bank = workspace ? workspace : workspace_;
                if (!bank || !bank->hasBuffer(GemmWorkspaceBuffers::FULL_A_FP16))
                    throw std::invalid_argument("Half-operand GDN group has no admitted half bank");
                const auto *half_bank = static_cast<const std::uint16_t *>(bank->getBuffer(GemmWorkspaceBuffers::FULL_A_FP16));
                // Bind every owner before the one shared producer; each group of
                // at most eight projections is one fixed-K launch on this stream.
                std::vector<FixedHalfProjectionGroup> groups;
                for (size_t first = 0; first < projections.size(); first += floating_gemm_abi::kMaxBatchedProjections)
                {
                    const size_t end = std::min(projections.size(), first + floating_gemm_abi::kMaxBatchedProjections);
                    const auto bind = [&](size_t index) {
                        const auto &p = projections[index];
                        const auto *engine = static_cast<const ROCmFloatingPointGemmKernel *>(p.kernel);
                        return FixedHalfProjectionGroup::single(half_bank,
                            static_cast<const std::uint16_t *>(engine->d_weights_),
                            static_cast<float *>(p.output->gpu_data_ptr()), p.n);
                    };
                    auto group = bind(first);
                    for (size_t index = first + 1; index < end; ++index)
                    {
                        const auto next = bind(index);
                        group.append(next.weight(0), next.output(0), next.columns(0));
                    }
                    groups.push_back(group);
                }
                (void)prepareFP16Operand(static_cast<const float *>(input->gpu_data_ptr()), m, k, bank);
                for (const auto &group : groups)
                    if (!runFixedKGroup(group, m, k, bank))
                        return false;
                return true;
            }
            if (operand_precision_ == FloatingActivationOperandPrecision::FP32 && m > 1 &&
                !VerifierKernelModeScope::active() && !currentProjectionRowWork(m) && !VerifierKernelModeScope::rowsFor(m) &&
                std::none_of(projections.begin(), projections.end(), [](const auto &p) {
                    return p.kernel && FloatingOutputPartitionScope::requiresFixedColumns(*p.kernel, p.n); }))
            {
                // Strict FP32 ordinary prefill: validate every consumer, then one
                // fixed-K launch per group of at most eight projections.
                if (input->native_type() != TensorType::FP32 || k != static_cast<int>(K_) ||
                    input->numel() < static_cast<size_t>(m) * static_cast<size_t>(k))
                    throw std::invalid_argument("Strict FP32 GDN group requires complete FP32 source rows");
                const auto *source = static_cast<const float *>(input->gpu_data_ptr());
                std::vector<FixedStrictFP32ProjectionGroup> groups;
                for (size_t first = 0; first < projections.size(); first += floating_gemm_abi::kMaxBatchedProjections)
                {
                    const size_t end = std::min(projections.size(), first + floating_gemm_abi::kMaxBatchedProjections);
                    const auto bind = [&](size_t index) {
                        const auto &p = projections[index];
                        const auto *engine = dynamic_cast<const ROCmFloatingPointGemmKernel *>(p.kernel);
                        if (!engine || engine->operand_precision_ != operand_precision_ || engine->precision_ != Precision::FP32 ||
                            engine->gpu_stream_ != gpu_stream_ || engine->rocm_device_id_ != rocm_device_id_ ||
                            static_cast<int>(engine->K_) != k || p.n != static_cast<int>(engine->N_) || p.bias ||
                            !p.output || p.output->native_type() != TensorType::FP32 || p.output->isMapped() ||
                            !p.output->gpu_data_ptr() || p.output->numel() < static_cast<size_t>(m) * p.n)
                            throw std::invalid_argument("Strict FP32 GDN subgroup has incompatible policy, output or stream");
                        return FixedStrictFP32ProjectionGroup::single(source,
                            static_cast<const float *>(engine->d_weights_), static_cast<float *>(p.output->gpu_data_ptr()), p.n);
                    };
                    auto group = bind(first);
                    for (size_t index = first + 1; index < end; ++index)
                    {
                        const auto next = bind(index);
                        group.append(next.weight(0), next.output(0), next.columns(0));
                    }
                    groups.push_back(group);
                }
                for (const auto &group : groups)
                    if (!runFixedKGroup(group, m, k, workspace ? workspace : workspace_))
                        return false;
                return true;
            }
            /*
             * FP16/BF16 weights use the fixed-order grouped projection kernel
             * for ordinary prefill as well as verifier rows. That kernel keeps
             * the K traversal and 16-bit conversion points independent of M,
             * which makes request padding and grouped publication byte-stable
             * without giving up one-launch grouped execution.
             */
            const bool fixed_columns = std::any_of(projections.begin(), projections.end(),
                [](const auto &projection) {
                    return projection.kernel && FloatingOutputPartitionScope::requiresFixedColumns(
                        *projection.kernel, projection.n);
                });
            if (precision_ != Precision::FP32 || m == 1 || fixed_columns)
            {
                return multiply_fused_verifier_rows_decode_equivalent(
                    input, projections, m, k, mpi_ctx, workspace);
            }
            if (input->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] FP32 activations are required");
                return false;
            }

            const float *d_input = static_cast<const float *>(input->gpu_data_ptr());
            if (!d_input)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] Input has no GPU data");
                return false;
            }
            DeviceWorkspaceManager *effective_workspace = workspace ? workspace : workspace_;

            std::vector<bool> completed(projections.size(), false);
            for (size_t i = 0; i < projections.size(); ++i)
            {
                if (completed[i])
                    continue;

                const auto &seed = projections[i];
                if (!seed.kernel || !seed.output || seed.bias)
                    continue;

                auto *seed_kernel = dynamic_cast<ROCmFloatingPointGemmKernel *>(seed.kernel);
                auto *seed_output = dynamic_cast<FP32Tensor *>(seed.output);
                if (!seed_kernel || seed_kernel->precision_ != Precision::FP32 ||
                    seed_kernel->rocm_device_id_ != rocm_device_id_ ||
                    static_cast<int>(seed_kernel->K_) != k ||
                    !seed_output || seed_output->isMapped())
                {
                    continue;
                }

                std::vector<size_t> group_indices;
                group_indices.push_back(i);
                for (size_t j = i + 1; j < projections.size(); ++j)
                {
                    const auto &candidate = projections[j];
                    if (completed[j] || !candidate.kernel || !candidate.output || candidate.bias ||
                        candidate.n != seed.n)
                    {
                        continue;
                    }

                    auto *candidate_kernel = dynamic_cast<ROCmFloatingPointGemmKernel *>(candidate.kernel);
                    auto *candidate_output = dynamic_cast<FP32Tensor *>(candidate.output);
                    if (!candidate_kernel || candidate_kernel->precision_ != Precision::FP32 ||
                        candidate_kernel->rocm_device_id_ != rocm_device_id_ ||
                        static_cast<int>(candidate_kernel->K_) != k ||
                        !candidate_output || candidate_output->isMapped())
                    {
                        continue;
                    }
                    group_indices.push_back(j);
                }

                if (group_indices.size() < 2)
                    continue;

                std::vector<const float *> a_ptrs;
                std::vector<const float *> b_ptrs;
                std::vector<float *> c_ptrs;
                a_ptrs.reserve(group_indices.size());
                b_ptrs.reserve(group_indices.size());
                c_ptrs.reserve(group_indices.size());

                bool group_valid = true;
                for (size_t index : group_indices)
                {
                    const auto &projection = projections[index];
                    auto *projection_kernel = dynamic_cast<ROCmFloatingPointGemmKernel *>(projection.kernel);
                    auto *fp32_output = dynamic_cast<FP32Tensor *>(projection.output);
                    float *d_output = fp32_output
                                          ? static_cast<float *>(fp32_output->gpu_data_ptr())
                                          : nullptr;
                    if (!projection_kernel || !projection_kernel->d_weights_ || !d_output)
                    {
                        group_valid = false;
                        break;
                    }
                    a_ptrs.push_back(d_input);
                    b_ptrs.push_back(static_cast<const float *>(projection_kernel->d_weights_));
                    c_ptrs.push_back(d_output);
                }

                if (!group_valid)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] Invalid batched projection group");
                    return false;
                }

                const int batch_count = static_cast<int>(group_indices.size());
                /*
                 * GDN alpha/beta projections use the same fixed reduction tree
                 * for decode and prefill.  hipBLAS may legally choose different
                 * reduction schedules across shapes, and ROCm graph capture has
                 * stricter library-call constraints after RCCL.  The small-N
                 * kernel is workspace-backed and graph-capturable.
                 */
                const bool use_small_n_fp32 =
                    m > 0 &&
                    seed.n > 0 && seed.n <= 64 &&
                    k > 0 &&
                    batch_count > 0 &&
                    batch_count <= static_cast<int>(
                        floating_gemm_abi::kMaxBatchedProjections);

                if (use_small_n_fp32)
                {
                    if (!validateROCmWorkspaceBinding(effective_workspace,rocm_device_id_,
                            "ROCmFloatingPointGemmKernel::custom_fused_fp32_bindings"))
                        return false;
                    const auto *live_rows = VerifierKernelModeScope::rowsFor(m)
                        ? VerifierKernelModeScope::rowsFor(m) : PrefillLiveRowsScope::rowsFor(m);
                    if (!rocmFp32_small_n_batched_projection(
                            capturedProjectionBindings<float>(a_ptrs,b_ptrs,c_ptrs),
                            m,
                            seed.n,
                            k,
                            rocm_device_id_,
                            gpu_stream_,
                    live_rows))
                    {
                        LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] Small-N FP32 batched projection failed"
                                  << " group_size=" << batch_count
                                  << " M=" << m << " N=" << seed.n << " K=" << k);
                        return false;
                    }

                    if (PerfStatsCollector::isDomainEnabled("kernel"))
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            "rocm_fp32_small_n_batched_projection_calls",
                            1.0,
                            "gemm",
                            "rocm:" + std::to_string(rocm_device_id_),
                            PerfStatsCollector::Tags{
                                {"m", std::to_string(m)},
                                {"n", std::to_string(seed.n)},
                                {"k", std::to_string(k)},
                                {"batch", std::to_string(batch_count)}});
                    }
                }
                else
                {
                    // Only the real BLAS consumer requires device pointer tables.
                    if (!stageBatchedPointers(a_ptrs,b_ptrs,c_ptrs,effective_workspace))
                        return false;
                    hipblas_kernel_->bindWorkspace(effective_workspace);
                    if (!hipblas_kernel_->executeBatchedOnStream(
                            ExplicitGPUStream{gpu_stream_},
                            d_batch_A_ptrs_,
                            d_batch_B_ptrs_,
                            d_batch_C_ptrs_,
                            m,
                            seed.n,
                            k,
                            batch_count,
                            false,
                            true,
                            1.0f,
                            0.0f))
                    {
                        LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] hipBLAS batched SGEMM failed"
                                  << " group_size=" << batch_count
                                  << " M=" << m << " N=" << seed.n << " K=" << k);
                        return false;
                    }

                if (PerfStatsCollector::isDomainEnabled("kernel"))
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            "rocm_fp32_batched_projection_calls",
                            1.0,
                            "gemm",
                            "rocm:" + std::to_string(rocm_device_id_),
                            PerfStatsCollector::Tags{
                                {"m", std::to_string(m)},
                                {"n", std::to_string(seed.n)},
                                {"k", std::to_string(k)},
                                {"batch", std::to_string(batch_count)}});
                    }
                }

                for (size_t index : group_indices)
                    completed[index] = true;
            }

            for (size_t i = 0; i < projections.size(); ++i)
            {
                if (completed[i])
                    continue;

                const auto &projection = projections[i];
                if (!projection.kernel || !projection.output)
                    return false;

                if (!projection.kernel->multiply_tensor(
                        input,
                        projection.output,
                        m,
                        projection.n,
                        k,
                        true,
                        1.0f,
                        0.0f,
                        projection.bias,
                        mpi_ctx,
                        -1,
                        workspace))
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::multiply_fused_tensor] Projection failed for "
                              << (projection.name ? projection.name : "unnamed"));
                    return false;
                }
            }

            return true;
        }

        bool ROCmFloatingPointGemmKernel::multiply_fused_verifier_rows_decode_equivalent(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k,
            const IMPIContext *mpi_ctx,
            DeviceWorkspaceManager *workspace)
        {
                for (const auto &projection : projections)
                    if (projection.original_output_slice)
                        throw std::invalid_argument("Floating fused original-output-slice arithmetic is not implemented; ordinary BLAS must not be replaced by verifier arithmetic");

            for (const auto &projection : projections)
                if (projection.kernel && projection.kernel->floatingActivationOperandPrecision() != operand_precision_)
                    throw std::invalid_argument("Floating verifier group mixes activation operand policies");
            if (m < 1)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] grouped verifier projection requires M>=1, got M="
                          << m);
                return false;
            }
            (void)mpi_ctx;
            if (!input || input->native_type() != TensorType::FP32 || projections.empty() || k <= 0)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection rejected: input="
                          << (input != nullptr)
                          << " input_type=" << (input ? static_cast<int>(input->native_type()) : -1)
                          << " projections=" << projections.size()
                          << " k=" << k);
                return false;
            }
            if (!gpu_stream_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection requires an explicit ROCm stream");
                return false;
            }

            DeviceWorkspaceManager *effective_workspace = workspace ? workspace : workspace_;
            if (!validateROCmWorkspaceBinding(
                    effective_workspace,
                    rocm_device_id_,
                    "ROCmFloatingPointGemmKernel::multiply_fused_verifier_rows_decode_equivalent"))
            {
                return false;
            }

            const float *d_input = static_cast<const float *>(input->gpu_data_ptr());
            if (!d_input)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection input has no ROCm device data");
                return false;
            }

            const bool half_operands = operand_precision_ == FloatingActivationOperandPrecision::FP16RNE;
            if (half_operands)
            {
                if (input->numel() < static_cast<size_t>(m) * static_cast<size_t>(k))
                    throw std::invalid_argument("Half verifier input exceeds declared source extent");
                for (const auto &projection : projections)
                {
                    const auto *engine = dynamic_cast<const ROCmFloatingPointGemmKernel *>(projection.kernel);
                    if (!engine || engine->precision_ != Precision::FP16 ||
                        engine->operand_precision_ != operand_precision_ || engine->gpu_stream_ != gpu_stream_ ||
                        engine->rocm_device_id_ != rocm_device_id_ || int(engine->K_) != k ||
                        int(engine->N_) != projection.n || !engine->d_weights_ || projection.bias ||
                        !projection.output || projection.output->native_type() != TensorType::FP32 ||
                        projection.output->numel() < static_cast<size_t>(m) * static_cast<size_t>(projection.n) ||
                        projection.output->isMapped() || !projection.output->gpu_data_ptr())
                        throw std::invalid_argument("Half verifier group has incompatible policy, output or stream");
                }

                if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE && m <= kShortHalfProjectionMaxRows && projections.size() > 1)
                {
                    // Bind every immutable owner before submitting the one shared
                    // half producer. Capture arguments replace device pointer tables.
                    const auto *half_bank = static_cast<const std::uint16_t *>(
                        effective_workspace->getBuffer(GemmWorkspaceBuffers::FULL_A_FP16));
                    std::vector<FixedHalfProjectionGroup> groups;
                    groups.reserve((projections.size() + floating_gemm_abi::kMaxBatchedProjections - 1) /
                        floating_gemm_abi::kMaxBatchedProjections);
                    for (size_t first = 0; first < projections.size(); first += floating_gemm_abi::kMaxBatchedProjections)
                    {
                        const size_t end = std::min(projections.size(), first + floating_gemm_abi::kMaxBatchedProjections);
                        const auto bind = [&](size_t index) {
                            const auto &p = projections[index];
                            const auto *engine = static_cast<const ROCmFloatingPointGemmKernel *>(p.kernel);
                            return FixedHalfProjectionGroup::single(half_bank,
                                static_cast<const std::uint16_t *>(engine->d_weights_),
                                static_cast<float *>(p.output->gpu_data_ptr()), p.n);
                        };
                        auto group = bind(first);
                        for (size_t index = first + 1; index < end; ++index)
                        {
                            const auto next = bind(index);
                            group.append(next.weight(0), next.output(0), next.columns(0));
                        }
                        groups.push_back(group);
                    }
                    (void)prepareFP16Operand(d_input, m, k, effective_workspace);
                    for (const auto &group : groups)
                    {
                        if (!rocmFp16_short_projection_group(group, m, k, rocm_device_id_,
                                gpu_stream_, VerifierKernelModeScope::rowsFor(m))) return false;
                        if (PerfStatsCollector::isDomainEnabled("kernel"))
                        {
                            std::string widths;
                            for (int index = 0; index < group.size(); ++index)
                            {
                                if (index) widths += "+";
                                widths += std::to_string(group.columns(index));
                            }
                            PerfStatsCollector::addCounter("kernel", "rocm_fp16_short_projection_group_calls", 1.0,
                                "gemm", "rocm:" + std::to_string(rocm_device_id_),
                                {{"m", std::to_string(m)}, {"k", std::to_string(k)}, {"widths", widths},
                                 {"projections", std::to_string(group.size())}, {"columns", std::to_string(group.totalColumns())},
                                 {"physical_launches", "1"}, {"pointer_publications", "0"},
                                 {"activation", "fp16_rne"}, {"weight", "fp16"}, {"accumulation", "fp32"},
                                 {"output", "fp32"}, {"route", "fixed_order_fp16_short_group"}});
                        }
                    }
                    return true;
                }
                d_input = reinterpret_cast<const float *>(prepareFP16Operand(d_input, m, k, effective_workspace));
            }

            const int weight_dtype = (precision_ == Precision::BF16) ? 1 : 0;
            const char *dtype_tag = precision_ == Precision::FP32 ? "fp32" :
                (precision_ == Precision::BF16 ? "bf16" : "fp16");
            std::vector<bool> completed(projections.size(), false);

            for (size_t seed_index = 0; seed_index < projections.size(); ++seed_index)
            {
                if (completed[seed_index])
                    continue;

                const auto &seed = projections[seed_index];
                if (!seed.kernel || !seed.output || seed.bias || seed.n <= 0)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection invalid seed at "
                              << seed_index);
                    return false;
                }
                if (seed.output->native_type() != TensorType::FP32 || seed.output->isMapped())
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection output must be unmapped FP32 at "
                              << seed_index);
                    return false;
                }

                std::vector<size_t> group_indices;
                group_indices.push_back(seed_index);
                for (size_t candidate_index = seed_index + 1; candidate_index < projections.size(); ++candidate_index)
                {
                    if (completed[candidate_index])
                        continue;
                    const auto &candidate = projections[candidate_index];
                    if (candidate.n == seed.n)
                        group_indices.push_back(candidate_index);
                }

                size_t group_offset = 0;
                while (group_offset < group_indices.size())
                {
                    const size_t group_count =
                        std::min(
                            floating_gemm_abi::kMaxBatchedProjections,
                            group_indices.size() - group_offset);
                    std::vector<const float *> a_ptrs(group_count, d_input);
                    std::vector<const float *> b_ptrs;
                    std::vector<float *> c_ptrs;
                    b_ptrs.reserve(group_count);
                    c_ptrs.reserve(group_count);

                    for (size_t local = 0; local < group_count; ++local)
                    {
                        const size_t projection_index = group_indices[group_offset + local];
                        const auto &projection = projections[projection_index];
                        auto *projection_kernel = dynamic_cast<ROCmFloatingPointGemmKernel *>(projection.kernel);
                        if (!projection_kernel ||
                            projection_kernel->precision_ != precision_ ||
                            projection_kernel->rocm_device_id_ != rocm_device_id_ ||
                            static_cast<int>(projection_kernel->K_) != k ||
                            projection_kernel->N_ != static_cast<size_t>(projection.n) ||
                            !projection_kernel->d_weights_)
                        {
                            LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection incompatible kernel at "
                                      << projection_index);
                            return false;
                        }

                        float *d_output = static_cast<float *>(projection.output->gpu_data_ptr());
                        if (!d_output)
                        {
                            LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection output has no ROCm data at "
                                      << projection_index);
                            return false;
                        }
                        b_ptrs.push_back(reinterpret_cast<const float *>(projection_kernel->d_weights_));
                        c_ptrs.push_back(d_output);
                    }

                    if (half_operands && !stageBatchedPointers(a_ptrs,b_ptrs,c_ptrs,effective_workspace))
                        return false;

                    // Both storage families share serial decode's fixed tree.
                    // Wide FP32 verifier rows must not re-enter generic BLAS.
                    const bool launched = half_operands
                        ? rocmFp16_batched_projection(d_batch_A_ptrs_, d_batch_B_ptrs_, d_batch_C_ptrs_,
                            m, seed.n, k, static_cast<int>(group_count), rocm_device_id_, gpu_stream_,
                            VerifierKernelModeScope::rowsFor(m))
                        : precision_ == Precision::FP32
                        ? rocmFp32_small_n_batched_projection(
                            capturedProjectionBindings<float>(a_ptrs,b_ptrs,c_ptrs),
                            m, seed.n, k,
                            rocm_device_id_, gpu_stream_, VerifierKernelModeScope::prefixForFloating(m), VerifierKernelModeScope::requestsFor(m))
                        : rocmFp32x16_batched_projection(
                            capturedProjectionBindings<std::uint16_t>(a_ptrs,b_ptrs,c_ptrs),
                            m,
                            seed.n,
                            k,
                            weight_dtype,
                            rocm_device_id_,
                            gpu_stream_,
                            VerifierKernelModeScope::prefixForFloating(m), VerifierKernelModeScope::requestsFor(m));
                    if (!launched)
                    {
                        LOG_ERROR("[ROCmFloatingPointGemmKernel] floating grouped verifier projection kernel failed"
                                  << " dtype=" << dtype_tag
                                  << " M=" << m
                                  << " N=" << seed.n
                                  << " K=" << k
                                  << " batch=" << group_count);
                        return false;
                    }

                    for (size_t local = 0; local < group_count; ++local)
                        completed[group_indices[group_offset + local]] = true;

                    if (PerfStatsCollector::isDomainEnabled("kernel"))
                    {
                        PerfStatsCollector::addCounter(
                            "kernel",
                            half_operands ? "rocm_fp16_fixed_grouped_projection_calls" :
                            precision_ == Precision::FP32 ? "rocm_fp32_small_n_batched_projection_calls"
                                                        : "rocm_fp32x16_grouped_verifier_projection_calls",
                            1.0,
                            "gemm",
                            "rocm:" + std::to_string(rocm_device_id_),
                            PerfStatsCollector::Tags{
                                {"dtype", dtype_tag},
                                {"m", std::to_string(m)},
                                {"n", std::to_string(seed.n)},
                                {"k", std::to_string(k)},
                                {"projections", std::to_string(group_count)},
                                {"batch", std::to_string(group_count)},
                                {"activation", half_operands ? "fp16_rne" : "fp32"},
                                {"accumulation", "fp32"}, {"output", "fp32"},
                                {"route", half_operands ? "fixed_order_fp16_batched_projection" :
                                    precision_ == Precision::FP32 ? "fixed_order_fp32_batched_projection"
                                                                : "fixed_order_fp32x16_batched_projection"}});
                    }

                    group_offset += group_count;
                }
            }

            return true;
        }

        bool ROCmFloatingPointGemmKernel::multiply_tensor_with_fused_swiglu(
            const TensorBase *gate,
            const TensorBase *up,
            TensorBase *output,
            int m, int n, int k,
            float alpha,
            float beta,
            DeviceWorkspaceManager *workspace)
        {
            // Decode work admission never changes the selected arithmetic program.
            if (m > 1 && currentProjectionRowWork(m) && !VerifierKernelModeScope::active())
                throw std::invalid_argument("Projection row intervals require explicit grouped Decode arithmetic for M>1");

            return run_fixed_order_swiglu_down(
                gate,
                up,
                output,
                m,
                n,
                k,
                alpha,
                beta,
                workspace,
                /*verifier_grouped_call=*/false);
        }

        bool ROCmFloatingPointGemmKernel::multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
            const TensorBase *gate,
            const TensorBase *up,
            TensorBase *output,
            int m, int n, int k,
            float alpha,
            float beta,
            DeviceWorkspaceManager *workspace)
        {
            return run_fixed_order_swiglu_down(
                gate,
                up,
                output,
                m,
                n,
                k,
                alpha,
                beta,
                workspace,
                /*verifier_grouped_call=*/true);
        }

        bool ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down(
            const TensorBase *gate,
            const TensorBase *up,
            TensorBase *output,
            int m,
            int n,
            int k,
            float alpha,
            float beta,
            DeviceWorkspaceManager *workspace,
            bool verifier_grouped_call)
        {
            if (operand_precision_ == FloatingActivationOperandPrecision::FP16RNE)
                throw std::invalid_argument("GDN-only half activation operands cannot execute an expert SwiGLU boundary");

            if (!gate || !up || !output || !d_weights_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] Null tensor or weights"
                          << " gate=" << (gate != nullptr)
                          << " up=" << (up != nullptr)
                          << " output=" << (output != nullptr)
                          << " weights=" << (d_weights_ != nullptr));
                return false;
            }
            if (m < 1 || n <= 0 || k <= 0 ||
                static_cast<size_t>(n) != N_ ||
                static_cast<size_t>(k) != K_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                          << "requires M>=1 and dimensions matching the down weights"
                          << " M=" << m << " N=" << n << " K=" << k
                          << " weight_N=" << N_ << " weight_K=" << K_);
                return false;
            }
            if (alpha != 1.0f || beta != 0.0f)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                          << "only alpha=1,beta=0 is supported for decode-equivalent verifier rows"
                          << " alpha=" << alpha << " beta=" << beta);
                return false;
            }
            if (!gpu_stream_)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                          << "an explicit non-default ROCm stream is required");
                return false;
            }
            if (gate->native_type() != TensorType::FP32 ||
                up->native_type() != TensorType::FP32 ||
                output->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                          << "requires FP32 gate/up/output tensors"
                          << " gate_type=" << static_cast<int>(gate->native_type())
                          << " up_type=" << static_cast<int>(up->native_type())
                          << " output_type=" << static_cast<int>(output->native_type()));
                return false;
            }

            const float *d_gate = static_cast<const float *>(gate->gpu_data_ptr());
            const float *d_up = static_cast<const float *>(up->gpu_data_ptr());
            float *d_output = static_cast<float *>(output->gpu_data_ptr());
            if (!d_gate || !d_up || !d_output)
            {
                LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                          << "gate/up/output must be resident on the ROCm device");
                return false;
            }

            float *d_mapped_output = nullptr;
            if (output->isMapped())
            {
                const size_t needed_bytes =
                    static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float);
                DeviceWorkspaceManager *effective_workspace = workspace ? workspace : workspace_;
                if (!validateROCmWorkspaceBinding(
                        effective_workspace,
                        rocm_device_id_,
                        "ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down"))
                {
                    return false;
                }
                if (!effective_workspace->hasBuffer(GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT) ||
                    effective_workspace->getBufferSize(GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT) < needed_bytes)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                              << "mapped output requires declared redirect workspace bytes="
                              << needed_bytes);
                    return false;
                }
                d_mapped_output = d_output;
                d_output = static_cast<float *>(
                    effective_workspace->getBuffer(GemmWorkspaceBuffers::ROCM_FP32_MAPPED_REDIRECT));
                if (!d_output)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                              << "redirect workspace resolved to null");
                    return false;
                }
            }

            int weight_dtype = 0;
            const char *dtype_tag = "fp32";
            switch (precision_)
            {
            case Precision::FP32:
                weight_dtype = 0;
                dtype_tag = "fp32";
                break;
            case Precision::FP16:
                weight_dtype = 1;
                dtype_tag = "fp16";
                break;
            case Precision::BF16:
                weight_dtype = 2;
                dtype_tag = "bf16";
                break;
            }

            ROCM_KERNEL_PROFILE_SCOPE_STREAM(ROCmKernelType::GEMM_ROCBLAS, static_cast<hipStream_t>(gpu_stream_));
            const auto *live_rows = VerifierKernelModeScope::rowsFor(m)
                ? VerifierKernelModeScope::rowsFor(m) : PrefillLiveRowsScope::rowsFor(m);
            bool success = rocmFloating_swiglu_down_projection(
                d_gate,
                d_up,
                d_weights_,
                d_output,
                m,
                n,
                k,
                weight_dtype,
                rocm_device_id_,
                gpu_stream_,
                    live_rows);

            if (success && d_mapped_output)
            {
                const hipError_t copy_status = hipMemcpyAsync(
                    d_mapped_output,
                    d_output,
                    static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float),
                    hipMemcpyDeviceToDevice,
                    static_cast<hipStream_t>(gpu_stream_));
                if (copy_status != hipSuccess)
                {
                    LOG_ERROR("[ROCmFloatingPointGemmKernel::run_fixed_order_swiglu_down] "
                              << "mapped-output copy failed: " << hipGetErrorString(copy_status));
                    return false;
                }
            }

            if (success && PerfStatsCollector::isDomainEnabled("kernel"))
            {
                PerfStatsCollector::addCounter(
                    "kernel",
                    verifier_grouped_call
                        ? "rocm_floating_grouped_verifier_swiglu_down_calls"
                        : "rocm_floating_fused_swiglu_down_calls",
                    1.0,
                    "gemm",
                    "rocm:" + std::to_string(rocm_device_id_),
                    PerfStatsCollector::Tags{
                        {"dtype", dtype_tag},
                        {"m", std::to_string(m)},
                        {"n", std::to_string(n)},
                        {"k", std::to_string(k)},
                        {"route", "fixed_order_floating_swiglu_down"},
                        {"verifier", verifier_grouped_call ? "1" : "0"}});
            }
            return success;
        }

        // =====================================================================
        // ITensorKernel interface
        // =====================================================================

        bool ROCmFloatingPointGemmKernel::supports_device(int device_idx) const
        {
            // This kernel only supports ROCm devices
            if (device_idx < 0)
            {
                return false; // CPU not supported
            }

            // Check against DeviceManager
            const auto &dm = DeviceManager::instance();
            if (static_cast<size_t>(device_idx) >= dm.devices().size())
            {
                return false;
            }

            const auto &dev = dm.devices()[device_idx];
            return (dev.type == ComputeBackendType::GPU_ROCM && dev.device_id == rocm_device_id_);
        }

        void ROCmFloatingPointGemmKernel::bindGPUStream(ExplicitGPUStream stream)
        {
            gpu_stream_ = stream.get();
            /* The shared hipBLAS handle is bound atomically with each launch. */
        }

        void ROCmFloatingPointGemmKernel::clearGPUStreamBinding()
        {
            gpu_stream_ = nullptr;
        }

        std::unique_ptr<ITensorGemm::VerifierKernelModeScope>
        ROCmFloatingPointGemmKernel::beginVerifierDecodeEquivalentScope(std::optional<DeviceRowRange> rows)
        {
            return ITensorGemm::beginVerifierDecodeEquivalentScope(rows);
        }

        bool ROCmFloatingPointGemmKernel::runFixedHalfProjection(
            const float *source, float *output, int m, int n, int k, DeviceWorkspaceManager *workspace)
        {
            const auto *half = prepareFP16Operand(source, m, k, workspace);
            std::vector<const float *> a{reinterpret_cast<const float *>(half)};
            std::vector<const float *> b{reinterpret_cast<const float *>(d_weights_)};
            std::vector<float *> c{output};
            if (!stageBatchedPointers(a, b, c, workspace)) return false;
            const auto *live_rows = VerifierKernelModeScope::rowsFor(m)
                ? VerifierKernelModeScope::rowsFor(m) : PrefillLiveRowsScope::rowsFor(m);
            const bool ok = rocmFp16_batched_projection(d_batch_A_ptrs_, d_batch_B_ptrs_, d_batch_C_ptrs_,
                m, n, k, 1, rocm_device_id_, gpu_stream_, live_rows);
            if (ok) PerfStatsCollector::addCounter("gemm", "rocm_fp16_fixed_projection_calls", 1.0,
                "gemm", "rocm:" + std::to_string(rocm_device_id_),
                PerfStatsCollector::Tags{{"m", std::to_string(m)}, {"n", std::to_string(n)},
                    {"k", std::to_string(k)}, {"activation", "fp16_rne"}, {"weight", "fp16"},
                    {"accumulation", "fp32"}, {"output", "fp32"}, {"route", "fixed_order_fp16_projection"}});
            return ok;
        }

        const void *ROCmFloatingPointGemmKernel::prepareFP16Operand(
            const float *source, int m, int k, DeviceWorkspaceManager *workspace)
        {
            if (operand_precision_ != FloatingActivationOperandPrecision::FP16RNE ||
                precision_ != Precision::FP16 || !source || !gpu_stream_ ||
                m <= 0 || k != static_cast<int>(K_))
                throw std::invalid_argument("Half operands require declared rows on an explicit stream");
            if (!validateROCmWorkspaceBinding(workspace, rocm_device_id_, "GDN half activation publication"))
                throw std::invalid_argument("Half activation publication has no canonical workspace");
            const size_t bytes = static_cast<size_t>(m) * static_cast<size_t>(k) * sizeof(std::uint16_t);
            if (!workspace->hasBuffer(GemmWorkspaceBuffers::FULL_A_FP16) ||
                workspace->getBufferSize(GemmWorkspaceBuffers::FULL_A_FP16) < bytes)
                throw std::invalid_argument("Half activation publication exceeds admitted FULL_A_FP16 extent");
            void *destination = workspace->getBuffer(GemmWorkspaceBuffers::FULL_A_FP16);
            if (!destination)
                throw std::invalid_argument("Half activation publication resolved an unbound bank");
            const auto *live = VerifierKernelModeScope::rowsFor(m)
                ? VerifierKernelModeScope::rowsFor(m) : PrefillLiveRowsScope::rowsFor(m);
            const auto rows = live ? *live : DeviceRowRange::fullyActive(m);
            if (rocmCastLiveFP32ToFP16(source, destination, rows,
                static_cast<size_t>(k), rocm_device_id_, static_cast<hipStream_t>(gpu_stream_)) != hipSuccess)
                throw std::runtime_error("Half activation publication failed on its exact consumer stream");
            PerfStatsCollector::addCounter("gemm", "rocm_fp16_operand_cast_calls", 1.0,
                "gemm", "rocm:" + std::to_string(rocm_device_id_),
                PerfStatsCollector::Tags{{"m", std::to_string(m)}, {"k", std::to_string(k)},
                    {"activation", "fp16_rne"}, {"route", live ? "device_live_rows" : "complete_rows"}});
            return destination;
        }

        template<class Operand>
        bool ROCmFloatingPointGemmKernel::runFixedKGroup(
            const FixedRaggedProjectionGroup<Operand> &group, int m, int k, DeviceWorkspaceManager *workspace)
        {
            constexpr bool half = std::is_same_v<Operand, std::uint16_t>;
            if (!gpu_stream_ || m <= 0 || k != static_cast<int>(K_) ||
                !validateROCmWorkspaceBinding(workspace, rocm_device_id_, "fixed-K projection"))
                throw std::invalid_argument("ROCm fixed-K projection requires its prepared geometry, stream and workspace");
            const auto operand = half ? fixedKHalfOperandForDevice(rocm_device_id_) : FixedKOperand::StrictFP32;
            const auto schedule = selectFixedKSchedule(operand, m, group.totalColumns());
            float *partials = nullptr;
            std::size_t partial_bytes = 0;
            if (fixedKScheduleNeedsPartials(schedule))
            {
                // The admitted bank is the shared policy bound at this row envelope.
                if (!workspace->hasBuffer(GemmWorkspaceBuffers::FIXED_K_PARTIALS))
                    throw std::invalid_argument("ROCm fixed-K projection lacks its admitted partial bank");
                partials = static_cast<float *>(workspace->getBuffer(GemmWorkspaceBuffers::FIXED_K_PARTIALS));
                partial_bytes = workspace->getBufferSize(GemmWorkspaceBuffers::FIXED_K_PARTIALS);
            }
            bool success = false;
            if constexpr (half)
                success = launchFixedKHalfProjection(group, m, k, rocm_device_id_, gpu_stream_, schedule, partials, partial_bytes);
            else
                success = launchFixedKFP32Projection(group, m, k, rocm_device_id_, gpu_stream_, schedule, partials, partial_bytes);
            if (success)
            {
                std::string widths;
                for (int index = 0; index < group.size(); ++index)
                {
                    if (index) widths += "+";
                    widths += std::to_string(group.columns(index));
                }
                PerfStatsCollector::addCounter("gemm", "rocm_fixed_k_projection_calls", 1.0,
                    "gemm", "rocm:" + std::to_string(rocm_device_id_),
                    PerfStatsCollector::Tags{{"m", std::to_string(m)}, {"k", std::to_string(k)}, {"widths", widths},
                        {"projections", std::to_string(group.size())},
                        {"schedule", std::string(fixedKScheduleName(schedule))},
                        {"activation", half ? "fp16_rne" : "fp32"}, {"weight", half ? "fp16" : "fp32"},
                        {"accumulation", "fp32"}, {"output", "fp32"},
                        {"route", operand == FixedKOperand::HalfWmma ? "fixed_k_wmma" : "fixed_k_scalar_fma"}});
            }
            return success;
        }

        template bool ROCmFloatingPointGemmKernel::runFixedKGroup<std::uint16_t>(
            const FixedHalfProjectionGroup &, int, int, DeviceWorkspaceManager *);
        template bool ROCmFloatingPointGemmKernel::runFixedKGroup<float>(
            const FixedStrictFP32ProjectionGroup &, int, int, DeviceWorkspaceManager *);

        // =====================================================================
        // IWorkspaceConsumer interface
        // =====================================================================

        WorkspaceRequirements ROCmFloatingPointGemmKernel::getWorkspaceRequirements(
            int m, int, int k) const
        {
            return floating_gemm_workspace::projectionRequirements(m, k, operand_precision_);
        }

        void ROCmFloatingPointGemmKernel::bindWorkspace(DeviceWorkspaceManager *workspace)
        {
            workspace_ = workspace;
            hipblas_kernel_->bindWorkspace(workspace);
            d_batch_A_ptrs_ = nullptr;
            d_batch_B_ptrs_ = nullptr;
            d_batch_C_ptrs_ = nullptr;
        }

        bool ROCmFloatingPointGemmKernel::hasWorkspace() const
        {
            return workspace_ != nullptr;
        }

        DeviceWorkspaceManager *ROCmFloatingPointGemmKernel::getWorkspace() const
        {
            return workspace_;
        }

        // =====================================================================
        // Activation-activation GEMM (not supported)
        // =====================================================================

        bool ROCmFloatingPointGemmKernel::multiply_activations(
            const float * /*A*/, const float * /*B*/, float * /*C*/,
            int /*m*/, int /*n*/, int /*k*/,
            bool /*transpose_B*/,
            float /*alpha*/, float /*beta*/,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/)
        {
            LOG_ERROR("[ROCmFloatingPointGemmKernel] multiply_activations not supported - use dedicated attention kernel");
            return false;
        }

        bool ROCmFloatingPointGemmKernel::multiply_activations_strided(
            const float * /*A*/, const float * /*B*/, float * /*C*/,
            int /*m*/, int /*n*/, int /*k*/,
            int /*lda*/, int /*ldb*/, int /*ldc*/,
            bool /*transpose_B*/,
            float /*alpha*/, float /*beta*/,
            const IMPIContext * /*mpi_ctx*/,
            int /*device_idx*/)
        {
            LOG_ERROR("[ROCmFloatingPointGemmKernel] multiply_activations_strided not supported - use dedicated attention kernel");
            return false;
        }

        // =====================================================================
        // IKernelSnapshotCapable interface
        // =====================================================================

        KernelSnapshotInfo ROCmFloatingPointGemmKernel::getKernelSnapshotInfo() const
        {
            return KernelSnapshotInfo::gemm()
                .withInput("A", "input activations [m, k]", KernelBufferDtype::FP32)
                .withWeight("B", "weight matrix [n, k]", KernelBufferDtype::FP32)
                .withOutput("C", "output matrix [m, n]", KernelBufferDtype::FP32)
                .withScalar("precision", "computation precision (FP32/FP16/BF16)", KernelBufferDtype::INT32)
                .withScalar("N", "output features", KernelBufferDtype::INT32)
                .withScalar("K", "input features", KernelBufferDtype::INT32)
                .withScalar("rocm_device_id", "ROCm device ID", KernelBufferDtype::INT32);
        }

    } // namespace rocm
} // namespace llaminar2
