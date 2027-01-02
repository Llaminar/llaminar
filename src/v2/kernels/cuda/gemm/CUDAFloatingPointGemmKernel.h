/**
 * @file CUDAFloatingPointGemmKernel.h
 * @brief CUDA GEMM kernel for floating-point tensors (FP32/FP16/BF16)
 *
 * Implements ITensorGemm using cuBLAS for floating-point weight tensors.
 * This is the CUDA counterpart to CPU FloatingPointGemmKernel.
 *
 * **Design**:
 * - Primary entry point: multiply_tensor() with type introspection
 * - Wraps CuBLASGemmKernel for actual computation
 * - Handles tensor type dispatch (FP32, FP16, BF16)
 * - All tensor data must be on GPU before calling
 * - Explicit GDN operand modes retain FP32 C and evaluate ordinary multi-row
 *   prefill with the fixed-K contract (scalar FMA for FP32, tensor-core MMA
 *   for FP16RNE after one exact half cast into named workspace), so prompt
 *   rows are independent of chunking and bucket size.
 *
 * **Usage**:
 * ```cpp
 * auto kernel = std::make_unique<CUDAFloatingPointGemmKernel>(weights, cuda_device_id);
 * kernel->multiply_tensor(activations, output, ...);
 * ```
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "kernels/common/FloatingOutputPartitionScope.h"
#include "kernels/FloatingActivationOperandPrecision.h"
#include "kernels/common/FixedHalfProjectionGroup.h"

#include "tensors/TensorKernels.h"
#include <memory>
#include <cstdint>
#include <vector>

namespace llaminar2
{
    // Forward declarations
    class TensorBase;
    class FP32Tensor;
    class FP16Tensor;
    class BF16Tensor;

    namespace cuda
    {
        // Forward declare the low-level cuBLAS kernel
        class CuBLASGemmKernel;

        /**
         * @brief CUDA GEMM kernel for floating-point weight tensors
         *
         * Implements ITensorGemm for FP32, FP16, and BF16 weight tensors using cuBLAS.
         *
         * **Supported Weight Types**:
         * - FP32Tensor → cublasSgemm
         * - FP16Tensor → cublasHgemm (Tensor Core accelerated on Volta+)
         * - BF16Tensor → cublasSgemmEx with BF16 (compute in FP32)
         *
         * **Memory Requirements**:
         * - Weight tensor must be on GPU (ensureOnDevice() called)
         * - Input activations (A) must be on GPU
         * - Output (C) must be on GPU
         *
         * **Thread Safety**:
         * - Single kernel instance should be used from one thread
         * - Context-owned cuBLAS submissions serialize handle configuration
         */
        class CUDAFloatingPointGemmKernel : public ITensorGemm, public IWorkspaceConsumer
        {
        public:
            /**
             * @brief Precision mode for cuBLAS GEMM
             */
            enum class Precision
            {
                FP32, ///< 32-bit float (cublasSgemm)
                FP16, ///< 16-bit float (cublasHgemm)
                BF16  ///< BFloat16 (cublasSgemmEx)
            };

            /**
             * @brief Construct kernel for floating-point weight tensor
             *
             * @param weights FP32/FP16/BF16 tensor (must be on GPU)
             * @param cuda_device_id CUDA device ID (from cudaGetDevice, NOT global index)
             * @param precision Prepared weight encoding.
             * @param operand_precision Immutable activation/compute policy; Native preserves existing dispatch.
             *
             * @throws std::runtime_error if weight type not supported or not on GPU
             */
            CUDAFloatingPointGemmKernel(
                const TensorBase *weights,
                int cuda_device_id,
                Precision precision = Precision::FP32,
                FloatingActivationOperandPrecision operand_precision = FloatingActivationOperandPrecision::Native);

            /**
             * @brief Construct kernel from raw device pointer (GPU pipeline path)
             *
             * Used when weights have been uploaded to a VRAM pool and the caller
             * already has the device pointer. No TensorBase needed.
             *
             * @param d_weights Device pointer to weight data (already on GPU)
             * @param N Output features (weight rows)
             * @param K Input features (weight cols)
             * @param cuda_device_id CUDA device ID
             * @param precision Precision mode
             * @param lifetime_owner Shared pointer that keeps the VRAM pool alive
             * @param operand_precision Immutable policy; FP16RNE requires FP16 weights and FP32 C.
             */
            CUDAFloatingPointGemmKernel(
                const void *d_weights,
                int N, int K,
                int cuda_device_id,
                Precision precision,
                std::shared_ptr<void> lifetime_owner,
                FloatingActivationOperandPrecision operand_precision = FloatingActivationOperandPrecision::Native);

            ~CUDAFloatingPointGemmKernel() override;

            // Non-copyable
            CUDAFloatingPointGemmKernel(const CUDAFloatingPointGemmKernel &) = delete;
            CUDAFloatingPointGemmKernel &operator=(const CUDAFloatingPointGemmKernel &) = delete;

            // Movable
            CUDAFloatingPointGemmKernel(CUDAFloatingPointGemmKernel &&) noexcept;
            CUDAFloatingPointGemmKernel &operator=(CUDAFloatingPointGemmKernel &&) noexcept;

            // =========================================================================
            // ITensorGemm interface - Primary entry points
            // =========================================================================

            /**
             * @brief Tensor-based GEMM with type introspection
             *
             * Inspects A and C tensor types and routes to appropriate cuBLAS call.
             * Currently supports FP32 activations/output.
             */
            bool multiply_tensor(
                const TensorBase *A, TensorBase *C,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const TensorBase *bias = nullptr,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1,
                DeviceWorkspaceManager *workspace = nullptr,
                int activation_row_offset = 0) override;

            /**
             * @brief Tensor-based GEMM with explicit dimensions
             */
            bool multiply_tensor(
                const TensorBase *A, TensorBase *C,
                int m, int n, int k,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const TensorBase *bias = nullptr,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1,
                DeviceWorkspaceManager *workspace = nullptr,
                int activation_row_offset = 0) override;

            /**
             * @brief Keep mirrored outputs on the same fixed column reduction as serial TP.
             * @param actual_columns Prepared physical N.
             * @param serial_columns Regular serial shard N, including nondivisible tails.
             * @return Recording scope; invalid prepared geometry throws.
             */
            std::unique_ptr<OutputPartitionEquivalenceScope>
            beginOutputPartitionEquivalenceScope(int actual_columns, int serial_columns) override
            {
                return FloatingOutputPartitionScope::begin(*this, actual_columns, serial_columns);
            }

            /** @return Immutable operand arithmetic used by preparation/fusion identity. */
            FloatingActivationOperandPrecision floatingActivationOperandPrecision() const noexcept override
            { return operand_precision_; }

            /** @return Whether this BF16 kernel supports the batch-invariant 3-limb Tensor-Core LM-head path. */
            bool canUseBF16ExactTCLMHead(const TensorBase *A, const TensorBase *C,
                int m, int n, int k, const TensorBase *bias, int activation_row_offset = 0) const noexcept;

            /**
             * @brief Enqueue batch-invariant 3-limb exact BF16 Tensor-Core LM-head (`0-ULP M=1 == M=2..N`).
             * @param A FP32 input activations (offset by @p activation_row_offset rows).
             * @param C FP32 output logits `[m, n]`.
             * @param m Physical rows. @param n Vocabulary columns. @param k Hidden width.
             * @param activation_row_offset Starting row offset in @p A.
             * @param row_range Optional borrowed prefix range. @param request_rows Optional request holes.
             */
            bool multiply_bf16_exact_tc_lmhead(
                const TensorBase *A, TensorBase *C,
                int m, int n, int k,
                int activation_row_offset = 0,
                const DeviceRowRange *row_range = nullptr,
                const DeviceRequestRowRanges *request_rows = nullptr);

            /**
             * @brief Select the same fixed-order arithmetic for serial and live verifier rows.
             * @param rows Optional controller-owned verifier geometry.
             * @return Scope carrying device-owned active rows to cast and projection.
             */
            std::unique_ptr<VerifierKernelModeScope> beginVerifierDecodeEquivalentScope(
                std::optional<DeviceRowRange> rows = std::nullopt) override
            {
                return ITensorGemm::beginVerifierDecodeEquivalentScope(rows);
            }

            /** @return Prepared physical output width used by admission and equivalence checks. */
            int get_n() const override { return static_cast<int>(N_); }

            /** @return Prepared reduction width, independent of mirrored output ownership. */
            int get_k() const override { return static_cast<int>(K_); }

            bool supports_fused_projection() const override { return true; }

            /** @brief Bind independent live request rows only to native floating fixed-order kernels. */
            std::unique_ptr<VerifierKernelModeScope> beginFloatingRequestRowsScope(DeviceRequestRowRanges rows) override
            {
                if(operand_precision_!=FloatingActivationOperandPrecision::Native)
                    throw std::invalid_argument("Counted floating requests require native activation operands");
                return makeFloatingRequestRowsScope(rows);
            }

            bool multiply_fused_tensor(
                const TensorBase *input,
                const std::vector<TensorProjectionDesc> &projections,
                int m, int k,
                const IMPIContext *mpi_ctx = nullptr,
                DeviceWorkspaceManager *workspace = nullptr) override;

            bool multiply_fused_verifier_rows_decode_equivalent(
                const TensorBase *input,
                const std::vector<TensorProjectionDesc> &projections,
                int m, int k,
                const IMPIContext *mpi_ctx = nullptr,
                DeviceWorkspaceManager *workspace = nullptr) override;

            /**
             * @brief Fixed-order floating SwiGLU/down for decode-sized rows.
             *
             * Floating shared-expert decode uses FP32 gate/up activations even
             * when the down weights are FP16 or BF16.  This entry point handles
             * runtime-M rows with a graph-capturable CUDA kernel whose reduction
             * order is shared with the verifier grouped hook below.
             */
            bool multiply_tensor_with_fused_swiglu(
                const TensorBase *gate,
                const TensorBase *up,
                TensorBase *output,
                int m, int n, int k,
                float alpha = 1.0f, float beta = 0.0f,
                DeviceWorkspaceManager *workspace = nullptr) override;

            /**
             * @brief Grouped verifier SwiGLU/down with serial-decode math order.
             *
             * The implementation is a real grouped CUDA path: rows are launched
             * together for runtime M, but each output dot product walks K and
             * reduces in the same order as the M=1 decode call.
             */
            bool multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
                const TensorBase *gate,
                const TensorBase *up,
                TensorBase *output,
                int m, int n, int k,
                float alpha = 1.0f, float beta = 0.0f,
                DeviceWorkspaceManager *workspace = nullptr) override;

            /**
             * @brief Activation-activation GEMM (not supported for FP CUDA kernel)
             *
             * CUDAFloatingPointGemmKernel is for weight projections only.
             * For activation-activation GEMM, use a dedicated attention kernel.
             */
            bool multiply_activations(
                const float *A, const float *B, float *C,
                int m, int n, int k,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            /**
             * @brief Strided activation-activation GEMM (not supported)
             */
            bool multiply_activations_strided(
                const float *A, const float *B, float *C,
                int m, int n, int k,
                int lda, int ldb, int ldc,
                bool transpose_B = true,
                float alpha = 1.0f, float beta = 0.0f,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1) override;

            // =========================================================================
            // ITensorKernel interface
            // =========================================================================

            bool supports_device(int device_idx) const override;

            void bindGPUStream(ExplicitGPUStream stream) override;
            void clearGPUStreamBinding() override;

            WorkspaceRequirements getWorkspaceRequirements(int m, int n = 0, int k = 0) const override;
            void bindWorkspace(DeviceWorkspaceManager *workspace) override;
            void unbindWorkspace() override;
            bool hasWorkspace() const override { return bound_workspace_ != nullptr; }
            DeviceWorkspaceManager *getWorkspace() const override { return bound_workspace_; }

            // =========================================================================
            // IKernelSnapshotCapable interface
            // =========================================================================

            KernelSnapshotInfo getKernelSnapshotInfo() const override;

            /** @brief Export the exact live row-major GPU floating weights. */
            bool exportContiguousFloatingPointWeights(
                ContiguousFloatingPointWeightDescriptor &out) const override;

            // =========================================================================
            // Accessors
            // =========================================================================

            int cuda_device_id() const { return cuda_device_id_; }
            size_t weight_rows() const { return N_; }
            size_t weight_cols() const { return K_; }
            Precision precision() const { return precision_; }

        private:
            const TensorBase *weights_; // Weight tensor (stored for metadata, may be null for pool path)
            const void *d_weights_;     // Device pointer to weight data
            int cuda_device_id_;
            Precision precision_;
            FloatingActivationOperandPrecision operand_precision_; ///< Immutable prepared arithmetic identity.
            size_t N_; // Output features (weight rows)
            size_t K_; // Input features (weight cols)

            // cuBLAS kernel (created at construction)
            std::unique_ptr<CuBLASGemmKernel> cublas_kernel_;

            // Lifetime owner: keeps VRAM pool alive when constructed from raw pointer
            std::shared_ptr<void> lifetime_owner_;

            // Exact borrowed stream for capture; null means unbound and is rejected.
            void *gpu_stream_ = nullptr;

            DeviceWorkspaceManager *bound_workspace_ = nullptr;


            /**
             * @brief Publish live FP32 rows as FP16RNE on the consumer stream.
             * @param source Stable FP32 [m,k] source with all physical rows defined.
             * @param m Physical capacity; the verifier scope supplies the device-owned live range.
             * @param k Prepared reduction width.
             * @param workspace PMA-owned FULL_A_FP16 bank, retained through replay.
             * @return Borrowed half operand; no allocation or synchronization.
             * @throws std::invalid_argument Missing/mismatched complete-row storage.
             * @throws std::runtime_error The exact-stream cast cannot enqueue.
             */
            const void *prepareFP16Operand(const float *source, int m, int k,
                DeviceWorkspaceManager *workspace);

            /**
             * @brief Submit actual typed A/B through the fixed 256-part FP32 reduction.
             * @param input FP32 or FP16RNE [m,k], according to immutable operand mode.
             * @param output FP32 [m,n], with no hidden half result bank.
             * @param m Physical capacity with an optional device-owned live range.
             * @param n Prepared output width.
             * @param k Prepared reduction width.
             * @param workspace Persistent library scratch on the exact stream.
             * @return Enqueue success; emits source-owned arithmetic evidence.
             */
            bool submitFixedOperandProjection(const void *input, float *output, int m, int n, int k,
                DeviceWorkspaceManager *workspace);

            /**
             * @brief Submit ordinary fully-active multi-row explicit-operand projection.
             * @param input FP32/half A [m,k], selected by immutable policy.
             * @param output FP32 C [m,n]. @param m Fully-active rows.
             * @param n Prepared output width. @param k Prepared reduction width.
             * @param workspace Retained scratch. @return Submission success.
             * @details Half operands use submitFixedKHalfGroup(), FP32 submitFixedKFP32Group().
             */
            bool submitOperandProjection(const void *input, float *output, int m, int n, int k,
                DeviceWorkspaceManager *workspace);

            /**
             * @brief Submit one ordinary half-RNE group through the fixed-K contract.
             * @param group Published half bank, persistent half weights and FP32 outputs.
             * @param m Physical rows. @param k Prepared reduction width.
             * @param workspace Admitted scratch holding the bounded partition-chain bank.
             * @return Submission success; emits the schedule as PerfStats evidence.
             * @throws std::invalid_argument For a missing stream, workspace or bank.
             */
            bool submitFixedKHalfGroup(const FixedHalfProjectionGroup &group, int m, int k,
                DeviceWorkspaceManager *workspace);

            /**
             * @brief Submit one ordinary strict-FP32 group through the fixed-K scalar contract.
             * @param group FP32 source rows, persistent FP32 weights and FP32 outputs.
             * @param m Physical rows. @param k Prepared reduction width.
             * @param workspace Admitted scratch holding the bounded partition-chain bank.
             * @return Submission success; emits the schedule as PerfStats evidence.
             * @throws std::invalid_argument For a missing stream, workspace or bank.
             */
            bool submitFixedKFP32Group(const FixedStrictFP32ProjectionGroup &group, int m, int k,
                DeviceWorkspaceManager *workspace);

            bool run_fixed_order_swiglu_down(
                const TensorBase *gate,
                const TensorBase *up,
                TensorBase *output,
                int m,
                int n,
                int k,
                float alpha,
                float beta,
                DeviceWorkspaceManager *workspace,
                bool verifier_grouped_call);

        };

    } // namespace cuda
} // namespace llaminar2
