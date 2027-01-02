/**
 * @file TensorKernels.h
 * @brief Kernel interfaces for tensor operations
 *
 * All kernels accept IMPIContext (distributed coordination) and device_idx (execution device).
 * Kernels are created by tensors via createGemm(), createRoPE(), etc.
 *
 * @author David Sanftenberg
 * HC two-term input publication retains the original activated FP32 value,
 * backend nonlinear arithmetic and prepared projection/workspace authority.
 * Explicit CPU clone destinations carry their own admitted allocation owner;
 * source execution storage remains immutable throughout replication and transfer.
 */

#pragma once
#include "kernels/FloatingActivationOperandPrecision.h"
#include "kernels/common/Q8ResidualCorrection.h"
#include "kernels/PagedKVSnapshotRef.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "kernels/common/OriginalOutputSlice.h"
#include "kernels/common/GatedRMSNormProjection.h"
#include "kernels/CPUSharedGDNSnapshots.h"

#include "../backends/ExplicitGPUStream.h"
#include "../utils/MPIContext.h"
#include "../interfaces/IWorkspaceConsumer.h"
#include "../kernels/IPackedWeights.h"
#include "../kernels/GDNDeviceStateBinding.h"
#include "../kernels/gdn/GDNPreparedQK.h"
#include "../kernels/attention/AttentionExecutionPolicy.h"
#include "../kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "../kernels/common/DeviceRowRange.h"
#include "../kernels/common/DeviceRequestRowRanges.h"
#include "../kernels/common/ProjectionRowWork.h"
#include "NativeQuantisedFormatInfo.h"
#include "TensorType.h"
#include "BlockStructures.h"
#include "KernelSnapshotInfo.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>
#include <utility>

namespace llaminar2
{
    namespace gdn
    {
        struct MergedRecurrenceInput;
        struct GDNRetainedInvocationBinding;
        class IGDNPreparedRetainedInvocation;
    }

    namespace cpu::native_quantised
    {
        struct CPUNativeQuantisedPackedWeights;
    }

    // Forward declarations
    class ITensor; // Device-agnostic tensor interface
    class TensorBase;
    struct HCDownProjectionInput;
    class HCDownOutputPublication;
    struct PreparedEmbeddingHandle;
    struct Q8_1Block;
    class IDeviceContext; // For kernel execute() interface

    /**
     * @brief Immutable contiguous FP16/BF16/FP32 weight view exported by GEMM.
     *
     * ExpertOverlay uses this descriptor to move the exact live mathematical
     * weights without manufacturing a tensor mirror. The engine lifetime owns
     * `data`; callers must retain the exporting engine until all asynchronous
     * reads complete.
     */
    struct ContiguousFloatingPointWeightDescriptor
    {
        const void *data = nullptr;
        TensorType type = TensorType::FP32;
        int n = 0;
        int k = 0;
        std::size_t bytes = 0;

        /** @return Whether pointer, precision, geometry, and byte size agree. */
        [[nodiscard]] bool valid() const noexcept
        {
            std::size_t element_bytes = 0;
            switch (type)
            {
            case TensorType::FP16:
            case TensorType::BF16:
                element_bytes = sizeof(std::uint16_t);
                break;
            case TensorType::FP32:
                element_bytes = sizeof(float);
                break;
            default:
                return false;
            }
            if (!data || n <= 0 || k <= 0)
                return false;
            const auto elements = static_cast<std::size_t>(n) *
                                  static_cast<std::size_t>(k);
            return elements <= SIZE_MAX / element_bytes &&
                   bytes == elements * element_bytes;
        }
    };

    // =============================================================================
    // Fused Operation Configuration
    // =============================================================================

    /**
     * @brief Fused operation types that can be applied after GEMM
     *
     * These operations are fused into the GEMM kernel to avoid extra memory passes.
     */
    enum class GemmFusedOpType : uint8_t
    {
        None = 0, ///< No post-GEMM fusion
        SwiGLU,   ///< SwiGLU activation: output *= swish(gate) = output * gate * sigmoid(gate)
        Softmax,  ///< Row-wise softmax: output = softmax(output + mask)
        ReLU,     ///< ReLU activation: output = max(0, output)
        GeLU,     ///< GeLU activation: output = output * 0.5 * (1 + erf(output / sqrt(2)))
        SiLU      ///< SiLU/Swish activation: output = output * sigmoid(output)
    };

    /**
     * @brief Configuration for fused operations after GEMM
     *
     * This struct consolidates all fused operation parameters into a single
     * extensible configuration object. Use the static factory methods for
     * convenient construction.
     *
     * Design rationale:
     * - Avoids interface bloat from separate methods for each fused op
     * - Extensible: add new fused ops without breaking API
     * - Zero-cost when unused (default-constructed = no fusion)
     *
     * Usage:
     * @code
     * // No fusion (default)
     * kernel->multiply_with_precomputed_q8_1(..., GemmFusedOps::none());
     *
     * // SwiGLU fusion
     * kernel->multiply_with_precomputed_q8_1(..., GemmFusedOps::swiglu(gate_output));
     *
     * // Softmax fusion (for attention)
     * kernel->multiply_with_precomputed_q8_1(..., GemmFusedOps::softmax(1.0f / sqrt(d_k), mask));
     * @endcode
     */
    struct GemmFusedOps
    {
        GemmFusedOpType op_type = GemmFusedOpType::None;

        // --- SwiGLU parameters ---
        const float *gate_input = nullptr; ///< Gate tensor for SwiGLU [m, n] (output *= swish(gate))

        // --- Softmax parameters ---
        float softmax_scale = 1.0f;          ///< Pre-softmax scale (typically 1/sqrt(d_k))
        const float *softmax_mask = nullptr; ///< Additive mask before softmax [m, n] or nullptr
        bool is_causal = false;              ///< Apply causal (lower-triangular) mask
        int softmax_axis = 1;                ///< Axis for softmax reduction (typically 1 = row-wise)

        // --- Online softmax outputs (for flash attention) ---
        float *online_max = nullptr; ///< Output: per-row max values [m]
        float *online_sum = nullptr; ///< Output: per-row sum of exp values [m]

        // =========================================================================
        // Factory methods for convenient construction
        // =========================================================================

        /**
         * @brief No fused operation (default)
         */
        static GemmFusedOps none()
        {
            return GemmFusedOps{};
        }

        /**
         * @brief SwiGLU fusion: output = output * swish(gate) = output * gate * sigmoid(gate)
         *
         * Used in FFN: up_output = up_proj * swish(gate_proj)
         *
         * @param gate Gate tensor [m, n] (must match output dimensions)
         */
        static GemmFusedOps swiglu(const float *gate)
        {
            GemmFusedOps ops;
            ops.op_type = GemmFusedOpType::SwiGLU;
            ops.gate_input = gate;
            return ops;
        }

        /**
         * @brief Softmax fusion: output = softmax(output * scale + mask)
         *
         * Used in attention: scores = softmax(Q @ K^T / sqrt(d_k) + mask)
         *
         * @param scale Pre-softmax scale (typically 1/sqrt(d_k))
         * @param mask Optional additive mask [m, n] (nullptr = no mask)
         * @param causal Apply causal (lower-triangular) mask
         */
        static GemmFusedOps softmax(float scale = 1.0f, const float *mask = nullptr, bool causal = false)
        {
            GemmFusedOps ops;
            ops.op_type = GemmFusedOpType::Softmax;
            ops.softmax_scale = scale;
            ops.softmax_mask = mask;
            ops.is_causal = causal;
            return ops;
        }

        /**
         * @brief Online softmax for flash attention (returns max/sum for rescaling)
         *
         * @param scale Pre-softmax scale
         * @param out_max Output buffer for per-row max [m]
         * @param out_sum Output buffer for per-row exp sum [m]
         * @param mask Optional additive mask
         * @param causal Apply causal mask
         */
        static GemmFusedOps online_softmax(float scale, float *out_max, float *out_sum,
                                           const float *mask = nullptr, bool causal = false)
        {
            GemmFusedOps ops;
            ops.op_type = GemmFusedOpType::Softmax;
            ops.softmax_scale = scale;
            ops.softmax_mask = mask;
            ops.is_causal = causal;
            ops.online_max = out_max;
            ops.online_sum = out_sum;
            return ops;
        }

        /**
         * @brief Check if any fused operation is enabled
         */
        bool has_fusion() const { return op_type != GemmFusedOpType::None; }

        /**
         * @brief Check if specific operation type is enabled
         */
        bool is_swiglu() const { return op_type == GemmFusedOpType::SwiGLU; }
        bool is_softmax() const { return op_type == GemmFusedOpType::Softmax; }
    };

    // =============================================================================
    // Activation Format Enumeration
    // =============================================================================

    /**
     * @brief Activation precision format enumeration
     *
     * Used by ITensorGemm to dispatch to appropriate GEMM implementation
     * based on activation and weight precision.
     *
     * Format semantics:
     * - FP32: 32-bit floating point (IEEE 754 binary32)
     * - BF16: Brain Float 16 (truncated FP32, 8-bit exponent)
     * - FP16: Half precision (IEEE 754 binary16)
     * - INT8: 8-bit integer (quantized activation, needs INT32 accumulator)
     * - Q8_0: Quantized 8-bit with per-block scales (weight format, not activation)
     * - Q8_1: Quantized 8-bit with per-block scales + zero points (activation format)
     */
    enum class ActivationFormat
    {
        FP32, ///< 32-bit float (native CPU, universal fallback)
        BF16, ///< Brain Float 16 (AVX512_BF16, OneDNN native)
        FP16, ///< Half precision (FP16 instructions, OneDNN native)
        INT8, ///< Quantized 8-bit integer (AVX512-VNNI, INT32 accumulator)
        Q8_0, ///< Quantized 8-bit weight format (block-scaled)
        Q8_1  ///< Quantized 8-bit activation format (block-scaled with zero-point)
    };

    /**
     * @brief Block decoder strategy interface for quantized tensors (FP32 decode path)
     *
     * Provides format-specific dequantization for block-quantized formats.
     * Implementations MUST be header-only with always_inline to ensure zero overhead
     * when called from GEMM hot paths.
     *
     * Supported formats: IQ4_NL, Q6_K, Q8_0, etc.
     *
     * NOTE: This interface decodes to FP32. For integer GEMM kernels that want
     * native int-domain access, use IINT8Unpackable instead.
     */
    class ITensorGemmTileDataProvider
    {
    public:
        virtual ~ITensorGemmTileDataProvider() = default;

        /**
         * @brief Decode one quantized block to FP32
         *
         * CRITICAL: This method is called in GEMM hot path (thousands of times per matmul).
         * Must be marked always_inline and implemented in header for zero overhead.
         *
         * @param row_idx Row index in weight tensor
         * @param k_block_offset Block offset along K dimension (units of BLOCK_SIZE)
         * @param output Output buffer (must have space for BLOCK_SIZE floats, typically 32)
         */
        __attribute__((always_inline)) virtual void decode_block_at(size_t row_idx, size_t k_block_offset, float *output) const = 0;

        /**
         * @brief Get raw pointer to quantized block (for VNNI/int8 optimizations)
         *
         * @param row_idx Row index in weight tensor
         * @param k_block_offset Block offset along K dimension
         * @return Const pointer to raw quantized block structure
         */
        virtual const void *get_raw_block_at(size_t row_idx, size_t k_block_offset) const = 0;

        /**
         * @brief Get tensor dimensions
         */
        virtual size_t decoder_rows() const = 0;
        virtual size_t decoder_cols() const = 0;
        virtual size_t block_size() const = 0;
    };

    /**
     * @brief Base kernel interface
     *
     * All kernels inherit from ITensorKernel, which in turn inherits from
     * IKernelSnapshotCapable. This enforces that all kernel implementations
     * MUST implement getKernelSnapshotInfo() for snapshot support.
     *
     * @note The pure virtual getKernelSnapshotInfo() method is inherited
     *       from IKernelSnapshotCapable. Subclasses MUST override it or
     *       the code will not compile.
     */
    class ITensorKernel : public IKernelSnapshotCapable
    {
    public:
        virtual ~ITensorKernel() = default;

        /**
         * @brief Check if kernel supports specific backend
         *
         * @param device_idx Device index (-1 = CPU, ≥0 = GPU)
         * @return true if kernel can execute on this device
         */
        virtual bool supports_device(int device_idx) const = 0;

        /**
         * @brief Validate and bind the stream used by subsequent GPU dispatches.
         *
         * This non-virtual gateway is the only raw-handle entry point. It converts
         * the nullable ABI representation into ExplicitGPUStream before any kernel
         * implementation can observe it, so a null CUDA or HIP stream fails
         * immediately instead of becoming an implicit default-stream request.
         *
         * CPU kernels accept the validated binding and ignore it through the
         * default bindGPUStream() implementation.
         *
         * @param stream Non-null cudaStream_t or hipStream_t cast to void*.
         * @throws std::invalid_argument when @p stream is null.
         */
        void setGPUStream(void *stream)
        {
            bindGPUStream(ExplicitGPUStream{stream});
        }

        /**
         * @brief Install a stream that has already crossed the non-null boundary.
         *
         * Kernel implementations override this method rather than setGPUStream().
         * This ensures implementations cannot accidentally reinterpret null as a
         * default stream or as lifecycle teardown.
         *
         * @param stream Validated non-null GPU stream binding.
         */
        virtual void bindGPUStream(ExplicitGPUStream stream) { (void)stream; }

        /**
         * @brief Explicitly remove a borrowed GPU stream binding.
         *
         * Teardown is intentionally a different operation from stream
         * assignment so null can never masquerade as an execution stream.
         * CPU kernels retain the default no-op implementation.
         */
        virtual void clearGPUStreamBinding() {}

        // =====================================================================
        // Session Lifecycle (kernel state that depends on input data, not weights)
        // =====================================================================

        /**
         * @brief Reset any input-dependent cached state (session boundary)
         *
         * Called by the orchestrator when starting a new inference session
         * (after clear_cache). Kernels MUST reset any state that depends on
         * input data (token IDs, sequence lengths, position offsets).
         * Weight-dependent state (packed weights, GPU handles) is preserved.
         *
         * Default is no-op for kernels without dynamic state.
         */
        virtual void resetDynamicState() {}

        /**
         * @brief Check if this kernel has active input-dependent cached state
         *
         * Used by debug-mode assertions to verify no kernel retains stale
         * dynamic state after a session reset.
         *
         * @return true if the kernel has cached input-dependent data
         */
        virtual bool hasDynamicStateActive() const { return false; }
    };

    /**
     * @brief Matrix multiplication kernel (GEMM)
     *
     * C = alpha * A @ B + beta * C
     *
     * Implementations:
     * - CPUGemmKernel: OpenBLAS/MKL
     * - CUDAGemmKernel: cuBLAS + fused dequant for IQ4_NL
     * - ROCmGemmKernel: hipBLAS + fused dequant
     */
    // Forward declaration for workspace
    class DeviceWorkspaceManager;

    class ITensorGemm : public ITensorKernel
    {
    public:
        /** @return Immutable operand arithmetic included in floating fusion identity. */
        [[nodiscard]] virtual FloatingActivationOperandPrecision floatingActivationOperandPrecision() const noexcept
        {
            return FloatingActivationOperandPrecision::Native;
        }

        /**
         * @brief Independent recorder-local projection work selection.
         *
         * This alias shares the lightweight native-wrapper registry. Entering
         * work selection never enables decode-equivalent verifier arithmetic;
         * the caller preserves its original ordinary/grouped arithmetic scope.
         * Every backend must consume the same by-value descriptor before this
         * scope may be selected by a production graph.
         */
        using ProjectionWorkScope = ProjectionRowWorkScope;

        /**
         * @brief RAII token for verifier-only kernel dispatch modes.
         *
         * Some backends have multiple mathematically valid GEMV/GEMM dispatch
         * policies.  Normal inference can choose the fastest policy, but MTP
         * verifier publication needs rows to be reproducible against the
         * accepted serial-decode contract.  Backends that need a temporary
         * kernel mode override return a token from
         * beginVerifierDecodeEquivalentScope(); callers keep it alive while
         * running verifier row work and then let destruction restore the
         * previous backend mode. Row geometry is immutable recording metadata:
         * it borrows the controller's device count, never reads that count on
         * the host, and is copied into each captured kernel's arguments. Nested
         * adapter scopes inherit it; an explicit geometry replaces it only for
         * that scope. Destruction restores the enclosing capture transaction.
         */
        struct VerifierKernelModeScope
        {
            /** @brief Bind optional physical/live geometry for this recording scope. */
            explicit VerifierKernelModeScope(
                std::optional<DeviceRowRange> rows = std::nullopt)
                : previous_rows_(current_rows_), previous_requests_(current_requests_), previous_active_(current_active_)
            {
                if(rows && current_requests_)
                    throw std::invalid_argument("GEMM prefix/request selections cannot overlap");
                current_active_ = true;
                if (rows)
                    current_rows_ = rows;
            }

            /** @brief Restore metadata even when a nested launch throws. */
            virtual ~VerifierKernelModeScope()
            {
                current_rows_ = previous_rows_;
                current_requests_ = previous_requests_;
                current_active_ = previous_active_;
            }

            VerifierKernelModeScope(const VerifierKernelModeScope &) = delete;
            VerifierKernelModeScope &operator=(const VerifierKernelModeScope &) = delete;

            /**
             * @brief Whether recording requires serial-decode-equivalent arithmetic.
             * @return True within any verifier scope, including fully active rows.
             *
             * Optional row geometry describes launch extent, not the numerical
             * contract. A verifier with no device count still requires the
             * fixed reduction tree; nested scopes restore both independently.
             */
            [[nodiscard]] static bool active() noexcept { return current_active_; }

            /**
             * @brief Resolve borrowed launch metadata without reading device state.
             * @param physical_rows Matrix width used by this launch and its scratch.
             * @return The enclosing geometry, or null for fully active work.
             * @throws std::logic_error If a caller tries to reuse another matrix's extent.
             *
             * This is host recording context, not a live execution-state mirror.
             * GPU bridges copy the descriptor by value before this scope ends.
             */
            [[nodiscard]] static const DeviceRowRange *rowsFor(int physical_rows)
            {
                if(current_requests_)
                    throw std::logic_error("Request-local holes cannot be consumed as DeviceRowRange");
                return prefixForFloating(physical_rows);
            }

            /** @brief Explicit prefix alternative for updated floating request-aware launchers only. */
            [[nodiscard]] static const DeviceRowRange *prefixForFloating(int physical_rows)
            {
                if (current_rows_ && current_rows_->physicalRows() != physical_rows)
                    throw std::logic_error("Verifier launch row geometry disagrees with physical matrix");
                return current_rows_ ? &*current_rows_ : nullptr;
            }

            /** @brief Borrow request geometry for an updated floating launcher; never read counts here. */
            [[nodiscard]] static const DeviceRequestRowRanges *requestsFor(int physical_rows)
            {
                if(current_requests_ && current_requests_->physicalRows()!=physical_rows)
                    throw std::logic_error("Floating request geometry disagrees with physical matrix");
                return current_requests_ ? &*current_requests_ : nullptr;
            }

        protected:
            /** @brief Bind only the separate floating request scope, rejecting inherited prefixes. */
            explicit VerifierKernelModeScope(DeviceRequestRowRanges requests)
                : VerifierKernelModeScope(std::nullopt)
            {
                if(current_rows_)
                    throw std::invalid_argument("GEMM prefix/request selections cannot overlap");
                current_requests_=requests;
            }

        private:
            std::optional<DeviceRowRange> previous_rows_; ///< Enclosing recording metadata.
            std::optional<DeviceRequestRowRanges> previous_requests_; ///< Enclosing immutable floating request geometry.
            bool previous_active_; ///< Enclosing arithmetic contract on this recorder.
            inline static thread_local std::optional<DeviceRowRange> current_rows_;
            inline static thread_local std::optional<DeviceRequestRowRanges> current_requests_;
            inline static thread_local bool current_active_ = false;
        };

        /**
         * @brief Recorder-local live-row extent for ordinary padded prefill buckets.
         *
         * Unlike VerifierKernelModeScope, entering this scope never switches
         * arithmetic to serial-decode-equivalent verifier mode; it only publishes
         * the immutable device-owned live prefix pointer so prefill quantization
         * and GEMM kernels skip inactive tail rows (e.g. live=83 in a 128-row
         * bucket) without host count readbacks or recapture.
         */
        class PrefillLiveRowsScope final
        {
        public:
            explicit PrefillLiveRowsScope(std::optional<DeviceRowRange> rows)
                : previous_rows_(current_rows_)
            {
                if (rows && rows->countOwner())
                    current_rows_ = rows;
            }
            ~PrefillLiveRowsScope() { current_rows_ = previous_rows_; }
            PrefillLiveRowsScope(const PrefillLiveRowsScope &) = delete;
            PrefillLiveRowsScope &operator=(const PrefillLiveRowsScope &) = delete;

            [[nodiscard]] static const DeviceRowRange *rowsFor(int physical_rows) noexcept
            {
                if (current_rows_ && current_rows_->physicalRows() == physical_rows &&
                    current_rows_->countOwner())
                    return &*current_rows_;
                return nullptr;
            }

        private:
            std::optional<DeviceRowRange> previous_rows_;
            inline static thread_local std::optional<DeviceRowRange> current_rows_;
        };

    private:
        /** @brief Sealed request token; only explicitly implementing GEMM engines can create one. */
        struct FloatingRequestKernelModeScope final : VerifierKernelModeScope
        {
            friend class ITensorGemm;
        private:
            explicit FloatingRequestKernelModeScope(DeviceRequestRowRanges rows)
                : VerifierKernelModeScope(rows) {}
        };
    protected:
        /** @brief Create immutable thread-local metadata after a floating engine validates its policy. */
        static std::unique_ptr<VerifierKernelModeScope> makeFloatingRequestRowsScope(DeviceRequestRowRanges rows)
        { return std::unique_ptr<VerifierKernelModeScope>(new FloatingRequestKernelModeScope(rows)); }
    public:
        /**
         * @brief Enter counted request-major floating projection arithmetic.
         * @param rows Canonical borrowed request lengths and admitted physical stride.
         * @return Scope inherited by nested floating adapters; destruction restores prior metadata.
         * @throws std::logic_error For engines without this explicit implementation.
         *
         * This is a distinct API from DeviceRowRange. Quantized/unmodified engines
         * cannot silently interpret request-local holes as a contiguous prefix.
         */
        virtual std::unique_ptr<VerifierKernelModeScope> beginFloatingRequestRowsScope(DeviceRequestRowRanges rows)
        {
            (void)rows;
            throw std::logic_error("Prepared GEMM does not implement counted floating request projections");
        }

        /**
         * @brief RAII token for replicated-output arithmetic equivalence.
         *
         * A replicated projection may launch a full output matrix even though
         * the serial reference graph computes that matrix as column shards.
         * Generated GEMM/GEMV policy is allowed to depend on output width, so
         * those two ownership layouts can otherwise select different K-split
         * reduction trees and produce different FP32 bytes.  Keeping this token
         * alive tells a backend to launch the actual output width while choosing
         * arithmetic geometry from the declared serial partition width.
         */
        struct OutputPartitionEquivalenceScope
        {
            virtual ~OutputPartitionEquivalenceScope() = default;
        };

        /**
         * @brief Require a full-output projection to match serial shard arithmetic.
         *
         * @param actual_output_columns Number of columns physically produced by
         *        this invocation.
         * @param serial_partition_columns Number of columns produced by one
         *        regular partition of the serial reference graph. The final
         *        typed partition may contain fewer columns.
         * @return A scope token that must outlive every affected kernel launch.
         *
         * The default implementation accepts only the identity case. Backends
         * must opt in explicitly when the two widths differ; silently ignoring
         * the contract would reintroduce topology-dependent logits.
         */
        virtual std::unique_ptr<OutputPartitionEquivalenceScope>
        beginOutputPartitionEquivalenceScope(
            int actual_output_columns,
            int serial_partition_columns)
        {
            if (actual_output_columns <= 0 || serial_partition_columns <= 0)
            {
                throw std::invalid_argument(
                    "Output-partition equivalence requires positive column counts");
            }
            if (actual_output_columns != serial_partition_columns)
            {
                throw std::logic_error(
                    "This GEMM backend does not implement replicated-output serial-partition equivalence");
            }
            return nullptr;
        }

        /**
         * @brief Enter a verifier dispatch mode that preserves rowwise decode equivalence.
         *
         * Use this around serial verifier replay and grouped verifier kernels
         * whose outputs may be published into live MTP/KV/GDN state.  The method
         * is intentionally tensor-GEMM specific so stages do not need to know
         * whether CUDA, ROCm, or CPU implements the mode with generated policy
         * switches, deterministic reductions, or no-op scalar code.
         */
        virtual std::unique_ptr<VerifierKernelModeScope> beginVerifierDecodeEquivalentScope(
            std::optional<DeviceRowRange> rows = std::nullopt)
        {
            return std::make_unique<VerifierKernelModeScope>(rows);
        }

        /**
         * @brief Tensor-based matrix multiplication: C = alpha * A @ B + beta * C
         *
         * This interface accepts tensors directly, enabling:
         * - **Type introspection**: Kernel can detect activation format (FP32, Q8_1, BF16, etc.)
         * - **Zero-copy quantized path**: If A is Q8_1Tensor, skip float→Q8_1 conversion
         * - **Flexible output**: C can be any precision (FP32, BF16, etc.)
         *
         * **Dispatch logic** (typical implementation):
         * 1. Check A->native_type() to determine activation format
         * 2. If Q8_1: Use quantized blocks directly (via IQ8_1Decodable or block access)
         * 3. If FP32: Use FP32 GEMM path directly
         * 4. If BF16: Convert or use native BF16 GEMM if available
         *
         * @param A Input activations tensor [m, k] (any format)
         * @param C Output tensor [m, n] (must be mutable, typically FP32)
         * @param transpose_B Whether B (packed weights) is transposed (typical: true)
         * @param alpha Scale factor for A@B
         * @param beta Scale factor for existing C (for fused add)
         * @param bias Optional bias tensor [n] to add after GEMM (nullptr = no bias)
         * @param mpi_ctx MPI context for distributed execution
         * @param device_idx Device index for execution
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         * @param activation_row_offset Row offset into A to start reading from (default 0).
         *        Used by LMHeadStage to compute only the last token's logits during prefill,
         *        avoiding seq_len× redundant GEMM compute and D2H copy.
         *
         * @return true on success, false if format combination not supported
         *
         * @note Default implementation returns false (not supported).
         *       Kernels that include Tensors.h can override with optimized paths.
         */
        virtual bool multiply_tensor(
            const TensorBase *A, TensorBase *C,
            bool transpose_B = true,
            float alpha = 1.0f, float beta = 0.0f,
            const TensorBase *bias = nullptr,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            DeviceWorkspaceManager *workspace = nullptr,
            int activation_row_offset = 0)
        {
            (void)A;
            (void)C;
            (void)transpose_B;
            (void)alpha;
            (void)beta;
            (void)bias;
            (void)mpi_ctx;
            (void)device_idx;
            (void)workspace;
            (void)activation_row_offset;
            return false;
        }

        /**
         * @brief Tensor-based matrix multiplication with explicit dimensions
         *
         * This overload accepts explicit m, n, k dimensions, essential for:
         * - **Pre-allocated buffers**: Tensor shapes may be larger than actual data
         * - **Row-parallel GEMM**: Local output size differs from tensor allocation
         * - **Batched execution**: Processing subset of pre-allocated batch buffer
         *
         * @param A Input activations tensor [>=m, >=k] (actual data in first m rows)
         * @param C Output tensor [>=m, >=n] (writes to first m rows)
         * @param m Number of rows to process (may be < A->shape()[0])
         * @param n Number of output columns (may be < C->shape()[1])
         * @param k Number of input columns (may be < A->shape()[1])
         * @param transpose_B Whether B (packed weights) is transposed (typical: true)
         * @param alpha Scale factor for A@B
         * @param beta Scale factor for existing C (for fused add)
         * @param bias Optional bias tensor [n] to add after GEMM (nullptr = no bias)
         * @param mpi_ctx MPI context for distributed execution
         * @param device_idx Device index for execution
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         * @param activation_row_offset Row offset into A to start reading from (default 0).
         *        When non-zero, reads m rows starting at A[activation_row_offset, :].
         *
         * @return true on success, false if format combination not supported
         *
         * @note This is the PRIMARY GEMM interface. All implementations must provide this.
         *       This method:
         *       - Carries tensor type information for automatic format dispatch
         *       - Avoids parameter ordering ambiguity (transpose_B vs alpha vs beta)
         *       - Enables device coherence management
         *       - Supports shape validation and type checking
         */
        virtual bool multiply_tensor(
            const TensorBase *A, TensorBase *C,
            int m, int n, int k,
            bool transpose_B = true,
            float alpha = 1.0f, float beta = 0.0f,
            const TensorBase *bias = nullptr,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            DeviceWorkspaceManager *workspace = nullptr,
            int activation_row_offset = 0) = 0;

        /**
         * @brief Fused SwiGLU activation + GEMM: output = (silu(gate) * up) @ B
         *
         * Eliminates the separate SwiGLU kernel and intermediate FP32 write/read by
         * fusing the activation function with the subsequent quantization and GEMM.
         * On GPU: silu(gate)*up is computed and quantized in a single kernel launch.
         *
         * @return true if fused path executed, false to fall back to separate SwiGLU + GEMM
         */
        virtual bool multiply_tensor_with_fused_swiglu(
            const TensorBase *gate,
            const TensorBase *up,
            TensorBase *output,
            int m, int n, int k,
            float alpha = 1.0f, float beta = 0.0f,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            (void)gate;
            (void)up;
            (void)output;
            (void)m;
            (void)n;
            (void)k;
            (void)alpha;
            (void)beta;
            (void)workspace;
            return false; // Default: not supported, fall back to separate path
        }

        /**
         * @brief Grouped verifier-row SwiGLU + down projection.
         *
         * The MTP verifier publishes accepted rows from a runtime-M grouped graph,
         * but the published row must be numerically equivalent to serial decode.
         * Implementations that override this method must compute all verifier
         * rows through a grouped/concurrent path while preserving the M=1 decode
         * SwiGLU and GEMV contracts. Returning false is a hard capability miss:
         * stages must not hide an unsupported backend behind row-wise replay.
         *
         * @param gate Gate projection rows [m, k].
         * @param up Up projection rows [m, k].
         * @param output Down projection output [m, n].
         * @param m Verifier row count. Every supported value greater than one
         *        must use the grouped implementation; callers may not replay rows.
         * @param n Output width.
         * @param k Intermediate width.
         */
        virtual bool multiply_tensor_with_fused_swiglu_verifier_rows_decode_equivalent(
            const TensorBase *gate,
            const TensorBase *up,
            TensorBase *output,
            int m, int n, int k,
            float alpha = 1.0f, float beta = 0.0f,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            (void)gate;
            (void)up;
            (void)output;
            (void)m;
            (void)n;
            (void)k;
            (void)alpha;
            (void)beta;
            (void)workspace;
            return false;
        }

        /**
         * @brief Check if this kernel implements fused multi-projection
         *
         * Returning true is a production contract: multiply_fused_tensor() must
         * execute the complete bundle without reconstructing it as a sequence of
         * polymorphic multiply_tensor() calls.
         *
         * @return true only when the first-class fused implementation exists.
         */
        virtual bool supports_fused_projection() const
        {
            return false;
        }

        /**
         * @brief Provision persistent backend resources for fused projection capture.
         *
         * Fused projection implementations may use auxiliary streams, events,
         * descriptor tables, or other model-lifetime launch resources. Graph
         * capture cannot create those resources lazily from multiply_fused_tensor(),
         * so the owning compute stage calls this method from its typed
         * prepareGraphLaunch() lifecycle before beginCapture(). Implementations
         * must not execute model arithmetic or synchronize the device here.
         *
         * @param projection_count Maximum projection fan-out represented by the
         *        upcoming fused launch.
         * @return true when the fused launch is capture-ready.
         */
        virtual bool prepareFusedProjectionGraphCapture(
            size_t projection_count)
        {
            return projection_count > 0;
        }

        /**
         * @brief Prepare weights for efficient execution
         *
         * For CPU kernels: no-op (packing happens lazily in KernelFactory)
         * For GPU kernels: converts to INT8 + uploads to device memory
         *
         * Call this during weight preloading to avoid first-use overhead.
         * This is called by WeightManager::packGemmWeights() during preloading.
         */
        virtual void prepareWeights() {}

        /**
         * @brief Check whether weights have been successfully converted and uploaded.
         *
         * Returns true once prepareWeights() has completed everything it needs to do
         * (e.g. hipMemcpy/cudaMemcpy of VNNI data to device).  Callers can use this
         * to detect silent upload failures (prepareWeights() is void).
         */
        virtual bool weights_converted() const { return true; }

        /**
         * @brief Export a device-readable native-quantised weight descriptor.
         *
         * Backends that store weights in native-quantised form override this for
         * grouped MoE decode kernels. Unsupported formats return false so the
         * caller can use the existing sequential fallback.
         */
        virtual bool exportNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out)
        {
            out = {};
            return false;
        }

        /**
         * @brief Inspect already-prepared native-quantised device metadata without materializing weights.
         * @param out Receives the original resident descriptor, cleared on absence.
         * @return True only when immutable native device bytes already exist.
         * @note This const observation performs no allocation, device selection, GPU call,
         *       transfer, synchronization, conversion, publication or mutable caching.
         *       CPU/floating/unprepared engines return false; callers must not substitute an active export.
         */
        [[nodiscard]] virtual bool inspectPreparedNativeQuantisedMatrixDesc(DeviceNativeQuantisedMatrixDesc &out) const
        { out = {}; return false; }

        /**
         * @brief Export unambiguous source provenance for prepared VNNI weights.
         *
         * The device descriptor carries the canonical execution codebook. This
         * second identity preserves distinctions such as Q4_1 versus Q4_K and
         * Q8_0 versus normalized Q8_1/Q8_K for cross-tier migration.
         * Unsupported or provenance-free engines return false and clear @p out.
         */
        virtual bool exportNativeQuantisedSourceIdentity(
            NativeQuantisedSourceIdentity &out) const
        {
            out = {};
            return false;
        }

        /**
         * @brief Borrow immutable CPU NativeQuantised execution bytes for migration.
         *
         * CPU prepared kernels override this to expose their single authoritative
         * packed representation. The returned object remains owned by the engine
         * and is valid only while the caller retains that engine's shared lifetime.
         * GPU and non-NativeQuantised engines return null.
         */
        virtual const cpu::native_quantised::CPUNativeQuantisedPackedWeights *
        exportCPUNativeQuantisedPackedWeights() const
        {
            return nullptr;
        }

        /**
         * @brief Borrow the mutable final CPU NativeQuantised byte range for a
         * retired ExpertOverlay physical slot.
         *
         * This is an infrastructure-only mutation boundary. The caller must
         * own the slot through the ExpertOverlay residency fabric and may
         * write the returned range only after the old residency epoch's ticket
         * barrier has drained. Ordinary kernels, stages, and coherence callers
         * must use @ref exportCPUNativeQuantisedPackedWeights instead.
         *
         * @return Engine-owned final execution bytes, or an empty span when
         *         the prepared engine cannot participate in slot recycling.
         */
        virtual std::span<std::uint8_t>
        exportRetiredCPUNativeQuantisedStorage() noexcept
        {
            return {};
        }

        /**
         * @brief Open a new publication generation of an acquired overlay slot.
         *
         * Infrastructure-only, like @ref exportRetiredCPUNativeQuantisedStorage. It
         * is called when a residency epoch acquires the slot, before any byte is
         * rewritten; until @ref admitCPUNativeQuantisedPublication succeeds, native
         * execution over the slot is rejected.
         *
         * @return The engine's final byte range, or empty for non-NativeQuantised engines.
         */
        virtual std::span<std::uint8_t> beginRetiredCPUNativeQuantisedRewrite() noexcept
        {
            return {};
        }

        /**
         * @brief Seal completely written CPU NativeQuantised bytes before publication.
         * @throws std::invalid_argument For reserved metadata bits.
         * @throws std::logic_error For an engine without CPU NativeQuantised weights.
         */
        virtual void admitCPUNativeQuantisedPublication()
        {
            throw std::logic_error("Engine has no CPU NativeQuantised publication to admit");
        }

        /**
         * @brief Borrow an immutable contiguous floating-point weight matrix.
         *
         * CPU and GPU floating GEMM engines override this with their exact live
         * FP16, BF16, or FP32 execution allocation. Quantized engines return
         * false and clear @p out. Retaining the engine pins the returned bytes.
         *
         * @param out Receives pointer, precision, geometry, and exact byte size.
         * @return True only when the engine executes from contiguous float data.
         */
        virtual bool exportContiguousFloatingPointWeights(
            ContiguousFloatingPointWeightDescriptor &out) const
        {
            out = {};
            return false;
        }

        /**
         * @brief Borrow mutable bytes from a retired CPU floating-point slot.
         *
         * This is the floating analogue of
         * @ref exportRetiredCPUNativeQuantisedStorage. Only the ExpertOverlay
         * physical residency fabric may write the range, after the old epoch's
         * inference-ticket barrier has drained.
         *
         * @return Engine-owned row-major bytes, or an empty span otherwise.
         */
        virtual std::span<std::uint8_t>
        exportRetiredCPUFloatingPointStorage() noexcept
        {
            return {};
        }

        // =====================================================================
        // Tensor-aware fused projection API (preferred for GPU execution)
        // =====================================================================

        /**
         * @brief Bind an authenticated original source interval to this leaf only.
         * @param slice Store-minted source/engine/physical-N/K identity.
         * @return Recording scope restored before any sibling projection.
         * @throws std::logic_error When this backend lacks exact source-slice arithmetic.
         *
         * This distinct typed operation intentionally does not relax the existing
         * two-int mirrored-output API. Floating ordinary BLAS has no authenticated
         * original-N algorithm contract and must reject rather than switch trees.
         */
        virtual std::unique_ptr<OutputPartitionEquivalenceScope>
        beginOriginalOutputSliceScope(const OriginalOutputSlice &slice)
        {
            slice.require(this, get_n(), get_k());
            throw std::logic_error("Original output slice requires a supported native quantized engine");
        }

        /**
         * @brief Descriptor for tensor-aware fused multi-projection GEMM
         *
         * Unlike FusedProjectionDesc which uses raw pointers, this uses TensorBase
         * objects which manage their own device placement. The kernel handles
         * all device synchronization internally.
         */
        struct TensorProjectionDesc
        {
            ITensorGemm *kernel;    ///< GEMM kernel for this projection (with packed weights)
            TensorBase *output;     ///< Output tensor [m, n] - kernel manages device placement
            int n;                  ///< Output dimension (columns)
            const TensorBase *bias; ///< Optional bias tensor [n] (nullptr = no bias)
            const char *name;       ///< Name for debug logging
            std::optional<OriginalOutputSlice> original_output_slice; ///< Store-authenticated source arithmetic, leaf-local.

            /** @brief Authenticate every declared source fact before shared quantization/enqueue. */
            void requireOriginalOutputSlice(int reduction) const
            {
                if (!original_output_slice) return;
                if (!kernel || n != kernel->get_n() || reduction != kernel->get_k())
                    throw std::invalid_argument("Original output slice has inconsistent projection N/K");
                original_output_slice->require(kernel, n, reduction);
            }

            /** @return This leaf's arithmetic scope, or no scope for an unchanged sibling. */
            std::unique_ptr<OutputPartitionEquivalenceScope> beginOriginalOutputSliceScope() const
            {
                if (!original_output_slice) return nullptr;
                requireOriginalOutputSlice(kernel ? kernel->get_k() : 0);
                return kernel->beginOriginalOutputSliceScope(*original_output_slice);
            }

            TensorProjectionDesc(ITensorGemm *k, TensorBase *out, int n_dim,
                                 const TensorBase *b = nullptr,
                                 const char *nm = nullptr,
                                 std::optional<OriginalOutputSlice> slice = std::nullopt)
                : kernel(k), output(out), n(n_dim), bias(b), name(nm),
                  original_output_slice(std::move(slice)) {}
        };

        /**
         * @brief Tensor-aware fused multi-projection GEMM
         *
         * This is the preferred API for GPU execution. Unlike multiply_fused() which
         * takes raw pointers, this takes ITensor objects which manage their own device
         * placement. The kernel handles all device synchronization internally.
         *
         * **Device Handling**:
         * - Input tensor: ensureOnDevice() called if needed
         * - Output tensors: allocated on device, then published through TransferEngine after write
         * - Weight tensors: managed by the kernel (already packed/uploaded)
         *
         * **For CPU execution**: Uses the backend's grouped/fused host implementation.
         * **For GPU execution**: Uses device pointers, no manual sync needed by caller.
         *
         * @param input Input tensor [m, k] (FP32)
         * @param projections Vector of tensor projection descriptors
         * @param m Number of rows (batch_size * seq_len)
         * @param k Input dimension (must match all kernels' K dimension)
         * @param mpi_ctx MPI context for distributed execution
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         *
         * @return true on success. False means the required production contract
         *         is unavailable or failed and must be treated as fatal by the stage.
         */
        virtual bool multiply_fused_tensor(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k,
            const IMPIContext *mpi_ctx = nullptr,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            (void)input;
            (void)projections;
            (void)m;
            (void)k;
            (void)mpi_ctx;
            (void)workspace;
            return false;
        }

        /**
         * @brief Grouped verifier-row projection with serial decode row math.
         *
         * MTP verifier graphs evaluate a runtime number of candidate rows together.
         * A normal GEMM kernel may legally change accumulation order across
         * rows, K tiles, or projection groups, but verifier rows that publish
         * recurrent/KV state need the same per-row numerical contract as M=1
         * serial decode. Implementations that override this method must:
         *
         * - process all requested rows in one grouped/concurrent kernel path;
         * - use the same activation quantization and per-row accumulation order
         *   as their M=1 decode GEMV path;
         * - write every projection output in the supplied batched tensors; and
         * - return false rather than silently falling back to row-wise stage
         *   replay when that contract is unsupported.
         *
         * The default implementation is unsupported. Stages use this as the
         * Phase 9.8 promotion gate before retiring older serial verifier helpers.
         */
        virtual bool multiply_fused_verifier_rows_decode_equivalent(
            const TensorBase *input,
            const std::vector<TensorProjectionDesc> &projections,
            int m, int k,
            const IMPIContext *mpi_ctx = nullptr,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            (void)input;
            (void)projections;
            (void)m;
            (void)k;
            (void)mpi_ctx;
            (void)workspace;
            return false;
        }

        /**
         * @brief Descriptor for fused multi-input down projections.
         *
         * Each descriptor has its own FP32 input (e.g., SwiGLU output per MoE expert),
         * unlike TensorProjectionDesc where all projections share one input.
         */
        struct FusedExpertDownDesc
        {
            ITensorGemm *kernel; ///< Down projection GEMM engine (with packed weights)
            const float *input;  ///< Per-expert FP32 input [k]
            float *output;       ///< Per-expert FP32 output [n]
            int n;               ///< Output dimension (d_model)
        };

        /**
         * @brief Fused multi-input GEMV for MoE expert down projections.
         *
         * Processes multiple (input, weight, output) triples in a single OMP region,
         * saving fork/join overhead (3×~8µs for 4 experts) and improving load balance
         * via nowait between projections (128 total chunks vs 4×32 with 28 threads).
         *
         * @param descs Array of expert down projection descriptors
         * @param num_descs Number of experts
         * @param m Always 1 for decode (single token)
         * @param k Input dimension (expert intermediate size)
         * @param workspace Invocation-owned scratch for all distinct expert inputs.
         * @return true after the complete bundle executes; false rejects the bundle.
         */
        virtual bool multiply_fused_expert_down(
            const FusedExpertDownDesc *descs, int num_descs,
            int m, int k, DeviceWorkspaceManager *workspace = nullptr)
        {
            (void)descs;
            (void)num_descs;
            (void)m;
            (void)k;
            (void)workspace;
            return false;
        }

        /**
         * @brief GEMM with pre-quantized Q8_1 activations, outputting Q8_1
         *
         * This method takes Q8_1 blocks as input and produces Q8_1 blocks as output,
         * avoiding double quantization that would occur if using FP32 intermediate values.
         *
         * @param q8_1_activations Pre-quantized Q8_1 blocks [m, k/32]
         * @param C_q8_1 Output Q8_1 blocks buffer [m, (n+31)/32 blocks]
         * @param m Number of rows (sequence length)
         * @param n Output features (columns)
         * @param k Input features
         * @param bias Optional bias vector [n] to add before requantization (nullptr = no bias)
         * @param accumulate Unused (Q8_1 output doesn't support accumulation)
         * @param mpi_ctx MPI context for distributed execution
         * @param device_idx Device index for execution
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         *
         * @return true on success, false if not supported
         */
        virtual bool multiply_with_precomputed_q8_1_to_q8_1(
            const void *q8_1_activations,
            void *C_q8_1,
            int m, int n, int k,
            const TensorBase *bias = nullptr,
            bool accumulate = false,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            // Default: not supported
            (void)q8_1_activations;
            (void)C_q8_1;
            (void)m;
            (void)n;
            (void)k;
            (void)bias;
            (void)accumulate;
            (void)mpi_ctx;
            (void)device_idx;
            (void)workspace;
            return false;
        }

        /**
         * @brief GEMM with pre-quantized Q8_1 input, outputting to Q16_1 format
         *
         * Performs C_q16 = A_q8 @ W, where A is pre-quantized Q8_1 and output is Q16_1.
         * This provides 256× more precision than Q8_1 output, critical for preserving
         * dynamic range in K projections for HybridQ16 attention.
         *
         * Use case: K projection in HybridQ16 mode where small values would be lost
         * in Q8_1 output due to high dynamic range (~130 max).
         *
         * @param q8_1_activations Pre-quantized Q8_1 activation blocks [m, k/32 blocks]
         * @param C_q16_1 Output Q16_1 blocks [m, n/block_size blocks] - must be pre-allocated
         * @param m Number of rows (sequence length)
         * @param n Output features (columns, must be divisible by block_size)
         * @param k Input features (rows in weight matrix)
         * @param q16_block_size Q16_1 block size: 32, 64, or 128 (should match head_dim)
         * @param bias Optional bias vector [n] to add before requantization (nullptr if none)
         * @param mpi_ctx MPI context
         * @param device_idx Device index
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         *
         * @return true on success
         */
        virtual bool multiply_with_precomputed_q8_1_to_q16_1(
            const void *q8_1_activations,
            void *C_q16_1,
            int m, int n, int k,
            int q16_block_size = 64,
            const TensorBase *bias = nullptr,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            // Default: not supported
            (void)q8_1_activations;
            (void)C_q16_1;
            (void)m;
            (void)n;
            (void)k;
            (void)q16_block_size;
            (void)bias;
            (void)mpi_ctx;
            (void)device_idx;
            (void)workspace;
            return false;
        }

        /**
         * @brief Tensor-based activation-activation matmul: C = alpha * A @ B^T + beta * C
         *
         * Type-aware dispatch based on tensor native_type():
         * - FP32 × FP32 → FP32: Standard OpenBLAS/OneDNN path
         * - BF16 × BF16 → FP32: OneDNN bf16bf16f32
         * - FP16 × FP16 → FP32: OneDNN fp16fp16f32
         * - Q8_1 × Q8_1 → FP32: Dequant both, FP32 matmul (attention scores are always FP32)
         *
         * @param A Left activation tensor [m, k]
         * @param B Right activation tensor [n, k] if transpose_B, [k, n] otherwise
         * @param C Output tensor [m, n]
         * @param transpose_B Whether to transpose B (true for Q@K^T)
         * @param alpha Scale factor (e.g., 1/sqrt(d_k) for attention)
         * @param beta Scale factor for existing C
         * @param mpi_ctx MPI context (nullptr = single node)
         * @param device_idx Device index (-1 = CPU, ≥0 = GPU)
         *
         * @return true on success, false if type combination not supported
         *
         * @note Default implementation returns false.
         *       Subclasses that include Tensors.h can override with type-aware dispatch.
         */
        virtual bool multiply_activations_tensor(
            const TensorBase *A, const TensorBase *B, TensorBase *C,
            bool transpose_B = true,
            float alpha = 1.0f, float beta = 0.0f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            // Default: not supported (TensorBase is only forward-declared here)
            // Subclasses that include Tensors.h can override with real implementation
            (void)A;
            (void)B;
            (void)C;
            (void)transpose_B;
            (void)alpha;
            (void)beta;
            (void)mpi_ctx;
            (void)device_idx;
            return false;
        }

        /**
         * @brief Strided activation-activation GEMM with custom leading dimensions
         *
         * Supports strided memory access for efficient multi-head attention without copying.
         * C = alpha * A @ B^T + beta * C (if transpose_B=true)
         * C = alpha * A @ B + beta * C (if transpose_B=false)
         *
         * @param A Left activation matrix with stride lda
         * @param B Right activation matrix with stride ldb
         * @param C Output matrix with stride ldc
         * @param m Number of rows in A and C
         * @param n Number of rows in B (transpose_B=true) or cols in B (transpose_B=false)
         * @param k Number of columns in A and B (transpose_B=true)
         * @param lda Leading dimension of A (stride between rows, typically ≥k)
         * @param ldb Leading dimension of B (stride between rows)
         * @param ldc Leading dimension of C (stride between rows, typically ≥n)
         * @param transpose_B Whether to transpose B
         * @param alpha Scale factor for A@B
         * @param beta Scale factor for existing C
         * @param mpi_ctx MPI context (nullptr = single node)
         * @param device_idx Device index (-1 = CPU, ≥0 = GPU)
         *
         * @return true on success, false on error
         *
         * @note Use case: Multi-head attention where Q/K/V heads are interleaved in memory.
         *       Instead of copying each head to contiguous buffer, use strides to access directly.
         *       Example: Q_all [num_heads, seq_len, head_dim] with lda = num_heads * head_dim
         */
        virtual bool multiply_activations_strided(
            const float *A, const float *B, float *C,
            int m, int n, int k,
            int lda, int ldb, int ldc,
            bool transpose_B = true,
            float alpha = 1.0f, float beta = 0.0f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)A;
            (void)B;
            (void)C;
            (void)m;
            (void)n;
            (void)k;
            (void)lda;
            (void)ldb;
            (void)ldc;
            (void)transpose_B;
            (void)alpha;
            (void)beta;
            (void)mpi_ctx;
            (void)device_idx;
            return false;
        }

        /**
         * @brief Virtual implementation for typed strided activation GEMM (type-erased)
         */
        virtual bool multiply_activations_strided_typed_impl(
            const void *A, const void *B, float *C,
            int m, int n, int k,
            int lda, int ldb, int ldc,
            bool transpose_B,
            float alpha, float beta,
            const IMPIContext *mpi_ctx,
            int device_idx,
            ActivationFormat format_A, ActivationFormat format_B)
        {
            (void)A;
            (void)B;
            (void)C;
            (void)m;
            (void)n;
            (void)k;
            (void)lda;
            (void)ldb;
            (void)ldc;
            (void)transpose_B;
            (void)alpha;
            (void)beta;
            (void)mpi_ctx;
            (void)device_idx;
            (void)format_A;
            (void)format_B;
            return false;
        }

        /**
         * @brief Template-based typed activation-activation GEMM
         *
         * Supports native-precision GEMM without forced FP32 conversion.
         * C = alpha * A @ B^T + beta * C (typed precision)
         *
         * **Precision Combinations**:
         * - (FP32, FP32) → FP32 GEMM (OpenBLAS/OneDNN)
         * - (BF16, BF16) → BF16 GEMM (OneDNN bf16bf16f32 on AVX512_BF16)
         * - (FP16, FP16) → FP16 GEMM (OneDNN fp16fp16f32)
         * - (INT8, INT8) → INT8 GEMM (OneDNN int8int8s32 on AVX512-VNNI)
         * - Mixed precisions → Convert to common format (lower precision preferred)
         *
         * @tparam ActT Activation element type (float, uint16_t, int8_t)
         * @tparam WeightT Weight element type (same options as ActT)
         *
         * @param A Left activation matrix [m, k]
         * @param B Right activation matrix [n, k] if transpose_B=true
         * @param C Output matrix [m, n] (always float* for now)
         * @param m Number of rows in A and C
         * @param n Number of rows in B (transpose_B=true) or cols (false)
         * @param k Number of columns in A and B (transpose_B=true)
         * @param transpose_B Whether to transpose B
         * @param alpha Scale factor for A@B
         * @param beta Scale factor for existing C
         * @param mpi_ctx MPI context (nullptr = single node)
         * @param device_idx Device index (-1 = CPU, ≥0 = GPU)
         * @param format Activation format hint (e.g. BF16 vs FP16 for uint16_t)
         *
         * @return true on success, false on error
         *
         * @note Default implementation returns false (not implemented).
         *       Kernels override to support specific precision combinations.
         */
        /**
         * @brief Template-based typed strided activation-activation GEMM
         *
         * Supports strided memory access with typed precision.
         * C = alpha * A @ B^T + beta * C (typed precision, strided)
         *
         * @tparam ActT Activation element type (float, uint16_t, int8_t)
         * @tparam WeightT Weight element type (same options as ActT)
         *
         * @param A Left activation matrix with stride lda
         * @param B Right activation matrix with stride ldb
         * @param C Output matrix with stride ldc (always float* for now)
         * @param m Number of rows in A and C
         * @param n Number of rows in B (transpose_B=true) or cols (false)
         * @param k Number of columns in A and B (transpose_B=true)
         * @param lda Leading dimension of A (stride between rows)
         * @param ldb Leading dimension of B (stride between rows)
         * @param ldc Leading dimension of C (stride between rows)
         * @param transpose_B Whether to transpose B
         * @param alpha Scale factor for A@B
         * @param beta Scale factor for existing C
         * @param mpi_ctx MPI context (nullptr = single node)
         * @param device_idx Device index (-1 = CPU, ≥0 = GPU)
         * @param format Activation format hint (e.g. BF16 vs FP16 for uint16_t)
         *
         * @return true on success, false on error
         *
         * @note Default implementation returns false (not implemented).
         *       Kernels override to support specific precision combinations.
         */
        template <typename ActT, typename WeightT>
        bool multiply_activations_strided_typed(
            const ActT *A, const WeightT *B, float *C,
            int m, int n, int k,
            int lda, int ldb, int ldc,
            bool transpose_B = true,
            float alpha = 1.0f, float beta = 0.0f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            ActivationFormat format = ActivationFormat::FP32)
        {
            ActivationFormat fmt_A = (std::is_same_v<ActT, float>) ? ActivationFormat::FP32 : format;
            ActivationFormat fmt_B = (std::is_same_v<WeightT, float>) ? ActivationFormat::FP32 : format;
            return multiply_activations_strided_typed_impl(
                static_cast<const void *>(A), static_cast<const void *>(B), C,
                m, n, k, lda, ldb, ldc, transpose_B, alpha, beta, mpi_ctx, device_idx, fmt_A, fmt_B);
        }

        /**
         * @brief Type-erased implementation for typed fused matmul+softmax with striding
         */
        virtual bool multiply_with_softmax_strided_typed_impl(
            const void *A, const void *B, float *C,
            int m, int n, int k,
            int lda, int ldb, int ldc,
            float scale,
            bool transpose_B,
            int softmax_axis,
            const float *mask,
            bool is_causal,
            const IMPIContext *mpi_ctx,
            int device_idx,
            ActivationFormat format_A,
            ActivationFormat format_B)
        {
            (void)A;
            (void)B;
            (void)C;
            (void)m;
            (void)n;
            (void)k;
            (void)lda;
            (void)ldb;
            (void)ldc;
            (void)scale;
            (void)transpose_B;
            (void)softmax_axis;
            (void)mask;
            (void)is_causal;
            (void)mpi_ctx;
            (void)device_idx;
            (void)format_A;
            (void)format_B;
            return false;
        }

        /**
         * @brief Template-based typed fused matmul+softmax with striding
         *
         * C = Softmax(A @ B^T / sqrt(k) + mask)
         *
         * @tparam ActT Activation element type (float, uint16_t, int8_t)
         * @tparam WeightT Weight element type (same options as ActT)
         *
         * @param A Left activation matrix [m, k]
         * @param B Right activation matrix [n, k] (transposed)
         * @param C Output matrix [m, n]
         * @param m Number of rows in A and C
         * @param n Number of rows in B
         * @param k Number of columns in A and B
         * @param transpose_B Whether to transpose B
         * @param softmax_axis Axis for softmax
         * @param mask Optional mask to add to logits before softmax
         * @param mpi_ctx MPI context
         * @param device_idx Device index
         * @param format Activation format hint (e.g. BF16 vs FP16 for uint16_t)
         *
         * @return true on success, false on error
         */
        template <typename ActT, typename WeightT>
        bool multiply_with_softmax_strided_typed(
            const ActT *A, const WeightT *B, float *C,
            int m, int n, int k,
            int lda, int ldb, int ldc,
            float scale = 1.0f,
            bool transpose_B = true,
            int softmax_axis = 1,
            const float *mask = nullptr,
            bool is_causal = false,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            ActivationFormat format = ActivationFormat::FP32)
        {
            ActivationFormat fmt_A = (std::is_same_v<ActT, float>) ? ActivationFormat::FP32 : format;
            ActivationFormat fmt_B = (std::is_same_v<WeightT, float>) ? ActivationFormat::FP32 : format;
            return multiply_with_softmax_strided_typed_impl(
                static_cast<const void *>(A), static_cast<const void *>(B), C,
                m, n, k, lda, ldb, ldc, scale, transpose_B, softmax_axis, mask, is_causal, mpi_ctx, device_idx, fmt_A, fmt_B);
        }

        // =============================================================================
        // Fused Multi-GEMM Interface (Activation Sharing)
        // =============================================================================
        // These methods enable fusing multiple GEMMs that share the same input activations.
        // For quantized kernels, this avoids redundant FP32→Q8_1 quantization passes.
        //
        // Use cases:
        // - FFN: gate + up projections share same input (FusedDualGEMM)
        // - Attention: Q + K + V projections share same input (FusedTripleGEMM)
        //
        // The workflow:
        // 1. Call quantize_activations() once to get reusable Q8_1 buffer
        // 2. Call multiply_with_precomputed_q8_1() N times, passing the same buffer
        // 3. Buffer can be a thread-local scratch to avoid allocation
        // =============================================================================

        /**
         * @brief Quantize FP32 activations to Q8_1 format for reuse across multiple GEMMs
         *
         * This method quantizes FP32 activations to Q8_1 blocks that can be reused
         * by multiple subsequent GEMM operations. This is the first step in the
         * fused multi-GEMM workflow.
         *
         * @param A Input FP32 activations [m, k]
         * @param q8_1_buffer Output buffer for Q8_1 blocks [m * k_blocks], where k_blocks = k/32
         *                    Must be pre-allocated with at least m * ((k+31)/32) * sizeof(Q8_1Block) bytes
         * @param m Number of rows in activation matrix
         * @param k Number of columns in activation matrix
         *
         * @return true on success, false if not supported (e.g., non-quantized kernel)
         *
         * @note This is a no-op for floating-point kernels that don't need quantization.
         *       For CPUQuantisedGemmKernel, this performs the FP32→Q8_1 conversion.
         *
         * @note Thread safety: This method is thread-safe. The output buffer can be
         *       thread-local to avoid contention.
         */
        virtual bool quantize_activations(
            const float *A,
            void *q8_1_buffer,
            int m, int k)
        {
            (void)A;
            (void)q8_1_buffer;
            (void)m;
            (void)k;
            return false; // Not implemented for non-quantized kernels
        }

        /**
         * @brief Get required buffer size for quantized activations
         *
         * @param m Number of rows in activation matrix
         * @param k Number of columns in activation matrix
         * @return Required buffer size in bytes, or 0 if quantization not supported
         */
        virtual size_t get_quantized_activation_buffer_size(int m, int k) const
        {
            (void)m;
            (void)k;
            return 0; // Not supported for non-quantized kernels
        }

        /**
         * @brief GEMM with pre-quantized activations (no redundant quantization)
         *
         * This method performs GEMM using pre-quantized Q8_1 activations from a prior
         * quantize_activations() call. This is the second step in the fused multi-GEMM
         * workflow and enables activation sharing across multiple GEMMs.
         *
         * Performance: When calling N GEMMs with the same input, this saves (N-1)
         * quantization passes compared to calling multiply_tensor() N times.
         *
         * @param q8_1_activations Pre-quantized Q8_1 blocks from quantize_activations()
         * @param C Output matrix [m, n] (FP32)
         * @param m Number of rows in activation matrix
         * @param n Number of columns in output (rows in weight matrix)
         * @param k Number of columns in activation matrix
         * @param bias Optional bias vector [n] to add after GEMM (nullptr = no bias)
         * @param accumulate If true, add to existing C; if false, overwrite
         * @param alpha Scale factor for GEMM result
         * @param beta Scale factor for existing C (only used if accumulate=true)
         * @param mpi_ctx MPI context for distributed execution
         * @param device_idx Device index (-1 = CPU)
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         *
         * @return true on success, false if not supported
         *
         * @note For non-quantized kernels, this returns false. Use multiply_tensor() instead.
         * @note The q8_1_activations buffer must have been populated by quantize_activations()
         *       with the same m and k dimensions.
         */
        virtual bool multiply_with_precomputed_q8_1(
            const void *q8_1_activations,
            float *C,
            int m, int n, int k,
            const TensorBase *bias = nullptr,
            bool accumulate = false,
            float alpha = 1.0f, float beta = 0.0f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            // Delegate to fused version with no fusion
            return multiply_with_precomputed_q8_1(
                q8_1_activations, C, m, n, k, bias, accumulate, alpha, beta,
                mpi_ctx, device_idx, GemmFusedOps::none(), workspace);
        }

        /**
         * @brief GEMM with pre-quantized activations and fused post-ops
         *
         * Extended version that supports fused operations (SwiGLU, Softmax, etc.)
         * after the GEMM computation. This enables single-pass execution of
         * common patterns like FFN (GEMM + SwiGLU) and attention (GEMM + Softmax).
         *
         * @param q8_1_activations Pre-quantized Q8_1 blocks from quantize_activations()
         * @param C Output matrix [m, n] (FP32)
         * @param m Number of rows in activation matrix
         * @param n Number of columns in output (rows in weight matrix)
         * @param k Number of columns in activation matrix
         * @param bias Optional bias vector [n] to add after GEMM (nullptr = no bias)
         * @param accumulate If true, add to existing C; if false, overwrite
         * @param alpha Scale factor for GEMM result
         * @param beta Scale factor for existing C (only used if accumulate=true)
         * @param mpi_ctx MPI context for distributed execution
         * @param device_idx Device index (-1 = CPU)
         * @param fused_ops Fused operation configuration (SwiGLU, Softmax, etc.)
         * @param workspace Optional pre-allocated workspace (nullptr = kernel allocates)
         *
         * @return true on success, false if not supported
         *
         * Example - SwiGLU fusion for FFN:
         * @code
         * // Compute gate projection first
         * gate_kernel->multiply_with_precomputed_q8_1(q8_acts, gate_out, m, n, k);
         *
         * // Compute up projection with fused SwiGLU
         * up_kernel->multiply_with_precomputed_q8_1(q8_acts, up_out, m, n, k,
         *     nullptr, false, 1.0f, 0.0f, nullptr, -1,
         *     GemmFusedOps::swiglu(gate_out));
         * @endcode
         */
        virtual bool multiply_with_precomputed_q8_1(
            const void *q8_1_activations,
            float *C,
            int m, int n, int k,
            const TensorBase *bias,
            bool accumulate,
            float alpha, float beta,
            const IMPIContext *mpi_ctx,
            int device_idx,
            const GemmFusedOps &fused_ops,
            DeviceWorkspaceManager *workspace = nullptr)
        {
            (void)q8_1_activations;
            (void)C;
            (void)m;
            (void)n;
            (void)k;
            (void)bias;
            (void)accumulate;
            (void)alpha;
            (void)beta;
            (void)mpi_ctx;
            (void)device_idx;
            (void)fused_ops;
            (void)workspace;
            return false; // Not implemented for non-quantized kernels
        }

        /**
         * @brief Check if this kernel supports the fused multi-GEMM interface
         *
         * @return true if quantize_activations() and multiply_with_precomputed_q8_1()
         *         are implemented
         */
        virtual bool supports_activation_sharing() const
        {
            return false; // Default: not supported
        }

        // =============================================================================
        // Weight Lifecycle Management
        //
        // Enables decoupling packed weights from GEMM engines for:
        // - Cross-NUMA expert migration (clone packed data to destination socket)
        // - Memory reclamation (release departed expert weights)
        // - Cross-device transfer (CPU ↔ GPU, phase 2)
        //
        // Default implementations are no-ops for backward compatibility.
        // Override in kernels that own packed weight data.
        // =============================================================================

        /**
         * @brief Detach packed weights from this kernel, transferring ownership.
         *
         * The kernel becomes invalid for computation after this call (hasWeights()
         * returns false). The caller receives a transferable IPackedWeights that
         * can be cloned to another NUMA node or converted to another device format.
         *
         * @return Owned packed weights, or nullptr if not supported / no weights.
         */
        virtual std::unique_ptr<IPackedWeights> detachWeights()
        {
            return nullptr; // Default: not supported
        }

        /**
         * @brief Clone packed weights without invalidating this kernel.
         *
         * Used for non-destructive expert replication/migration. Implementations
         * should include any source-format side payload needed to convert to a
         * different prepared format later (for example native quantized blocks
         * alongside CPU VNNI metadata).
         */
        virtual std::unique_ptr<IPackedWeights> cloneWeights() const
        {
            return nullptr; // Default: not supported
        }

        /**
         * @brief Clone weights into a caller-owned admitted CPU destination.
         * @param destination Final allocation placement and accounting owner.
         * @return Independent prepared storage with destination-bound leases.
         * @throws std::logic_error If this backend lacks the CPU copy contract.
         */
        virtual std::unique_ptr<IPackedWeights> cloneWeightsTo(CPUWeightStoragePlacement destination) const
        {
            (void)destination;
            throw std::logic_error("GEMM does not implement explicit CPU destination cloning");
        }

        /**
         * @brief Attach pre-packed weights to this kernel.
         *
         * Replaces any existing weights. The kernel takes ownership of the data.
         * After a successful attach, hasWeights() returns true and the kernel
         * is ready for computation.
         *
         * @param weights Pre-packed weights (must be compatible format)
         * @return true if attached successfully, false if format mismatch
         */
        virtual bool attachWeights(std::unique_ptr<IPackedWeights> weights)
        {
            (void)weights;
            return false; // Default: not supported
        }

        /**
         * @brief Release all packed weight data, freeing memory.
         *
         * The kernel becomes invalid for computation after this call.
         * Unlike detachWeights(), the data is destroyed rather than returned.
         * Use for departed experts whose weights are no longer needed.
         */
        virtual void releaseWeights() {}

        /**
         * @brief Check if this kernel has valid packed weights for computation.
         *
         * Returns false after detachWeights() or releaseWeights() until
         * new weights are attached via attachWeights().
         *
         * @return true if kernel has valid weights and can compute
         */
        virtual bool hasWeights() const { return true; }

        /**
         * @brief Bytes of owned packed/prepared weight data held by this engine.
         *
         * This is a non-mutating accounting hook. Implementations should not
         * clone, detach, or materialize lazy state just to answer this query.
         */
        virtual size_t packedWeightBytes() const { return 0; }

        /**
         * @brief Report whether the source weight tensor may release its bytes.
         *
         * Returning true is a strong lifetime guarantee: every subsequent
         * execution must use engine-owned or independently retained prepared
         * storage and must never dereference the TensorBase supplied during
         * construction. The conservative default is false.
         *
         * Graph builders and weight services use this capability before
         * retiring large raw MoE slabs. It prevents floating-point GEMM engines,
         * which intentionally retain a tensor view, from being mistaken for
         * self-contained packed NativeQuantised engines.
         */
        virtual bool canReleaseSourceWeightTensor() const { return false; }

        // =============================================================================
        // Weight Dimension Accessors (for Tensor Parallelism)
        // =============================================================================
        // These methods expose the actual dimensions of the packed weight matrix.
        // Essential for tensor parallelism where weights may be sharded:
        // - Column-parallel: N dimension is split across ranks
        // - Row-parallel: K dimension is split across ranks
        //
        // Callers can query these to determine actual local dimensions when weights
        // have been sharded, rather than assuming the full model dimensions.
        // =============================================================================

        /**
         * @brief Get the output dimension (N) of the weight matrix
         *
         * For sharded column-parallel weights (QKV, Gate/Up), this returns the
         * local N dimension (n_full / world_size), not the full model dimension.
         *
         * @return Number of output features this kernel produces, or 0 if unknown
         */
        virtual int get_n() const { return 0; }

        /**
         * @brief Get the input dimension (K) of the weight matrix
         *
         * For sharded row-parallel weights (Wo, Down), this returns the
         * local K dimension (k_full / world_size), not the full model dimension.
         *
         * @return Number of input features this kernel expects, or 0 if unknown
         */
        virtual int get_k() const { return 0; }
        /**
         * @brief Validate the exact selected composite binding without native work.
         * @param input Original already-materialized tensors and immutable policy.
         * @param output Original already-materialized projection destination.
         * @param n Exact prepared local output width.
         * @param k Exact prepared local reduction width.
         * @param workspace Original allocated invocation workspace.
         * @throws std::exception For unsupported or aliasing/incomplete storage.
         * @note This cold observation never allocates, uploads, selects a device,
         * reads a live value, initializes tables or issues a GPU operation.
         */
        virtual void validate_gated_rmsnorm_single_q8(GatedRMSNormProjectionInput input,
            TensorBase* output,int n,int k,DeviceWorkspaceManager* workspace) const
        { (void)input;(void)output;(void)n;(void)k;(void)workspace;
          throw std::logic_error("Selected prepared GEMM does not implement gated-norm SingleQ8 binding"); }

        /**
         * @brief Normalize/gate the retained FP32 source and consume its SingleQ8 immediately.
         * @param input Exact original in-place FP32 values, immutable gate/gamma and policy.
         * @param output Distinct original FP32 projection destination.
         * @param n Exact participant-local prepared output width.
         * @param k Exact participant-local prepared reduction width.
         * @param workspace Original admitted GEMM scratch; no buffer ownership is transferred.
         * @return Native successful submission on this engine's exact bound stream.
         * @throws std::logic_error When explicitly selected on an unsupported engine.
         * @note Only ordinary uncounted physicalM1 is admitted. Other complete
         * programs are selected at graph construction, never after a failure.
         */
        virtual bool multiply_gated_rmsnorm_single_q8(GatedRMSNormProjectionInput input,
            TensorBase* output,int n,int k,DeviceWorkspaceManager* workspace)
        { (void)input;(void)output;(void)n;(void)k;(void)workspace;
          throw std::logic_error("Selected prepared GEMM does not implement gated-norm SingleQ8"); }

        /** @brief Declare two Q8 activation banks against the actual native quantized source.
         * @param m Physical maximum rows retained by the stage.
         * @param n Exact prepared output width.
         * @param k Exact prepared reduction width.
         * @return Named instance-owned scratch, contributed to the canonical PMA BOM.
         * @throws std::logic_error If this selected backend/source lacks the operation.
         */
        virtual WorkspaceRequirements q8ResidualCorrectionWorkspaceRequirements(int m,int n,int k) const
        { (void)m;(void)n;(void)k;throw std::logic_error("Selected prepared GEMM does not implement two-term Q8 arithmetic"); }
        /** @brief Evaluate independent primary/residual Q8 integer dots and add once.
         * The original quantized weight codebook, scales, minima and IQ metadata
         * remain authoritative for both terms. No alternate weight copy is made.
         * @param input Prepared native FP32 source; no placement repair is permitted.
         * @param output Prepared distinct native FP32 destination.
         * @param rows Explicit physical/live geometry on its execution owner.
         * @param n Exact prepared output width.
         * @param k Exact prepared reduction width.
         * @param workspace Participant-owned already-admitted activation banks.
         * @throws std::logic_error For an unavailable explicitly selected implementation.
         */
        virtual void multiply_q8_residual_corrected(const TensorBase*input,TensorBase*output,
            DeviceRowRange rows,int n,int k,DeviceWorkspaceManager*workspace)
        { (void)input;(void)output;(void)rows;(void)n;(void)k;(void)workspace;
          throw std::logic_error("Selected prepared GEMM does not implement two-term Q8 arithmetic"); }

        /** @brief Execute original ordinary M1 HC-down with independently declared input/output publications.
         * @param input Original normalized FP32 and optional required norm-produced SingleQ8 view.
         * @param output Original FP32 down destination.
         * @param n Exact prepared output width.
         * @param k Exact prepared native K32 reduction width.
         * @param workspace Original consumer workspace; no allocation or rebinding is permitted.
         * @param output_publication Optional independently checked original reducer-output publication.
         * @return Success of the exact original selected producer/reducer program.
         * @throws std::logic_error Unless this engine implements the explicit publication operation.
         */
        virtual bool multiply_hc_down_projection(const HCDownProjectionInput&,TensorBase*,int,int,
            DeviceWorkspaceManager*,const HCDownOutputPublication* =nullptr)
        {throw std::logic_error("Selected prepared GEMM does not implement original HC-down publications");}

        /** @brief Original HC /4 SiLU, paired-Q8 publication and native projection.
         * @param input Raw bottleneck and retained activated FP32 destination.
         * @param output Original distinct FP32 projection output.
         * @param rows Original complete physical/live authority.
         * @param n Exact prepared output width.
         * @param k Exact prepared bottleneck width in complete32 blocks.
         * @param workspace Existing invocation-owned activation banks.
         * @throws std::logic_error For a source lacking this explicitly selected operation.
         */
        virtual void multiply_q8_residual_corrected(HCResidualDownInput input,TensorBase*output,
            DeviceRowRange rows,int n,int k,DeviceWorkspaceManager*workspace)
        { (void)input;(void)output;(void)rows;(void)n;(void)k;(void)workspace;
          throw std::logic_error("Selected prepared GEMM does not implement HC down two-term publication"); }

    };

    // Note: TensorBase alias already declared at top of file

    // ==========================================================================
    // Attention Mode Detection
    // ==========================================================================

    /**
     * @brief Attention computation mode for kernel dispatch
     *
     * Different attention scenarios require different kernel implementations
     * for optimal performance:
     *
     * - **PREFILL**: Processing a full prompt (GEMM-based, high parallelism)
     * - **DECODE**: Single new token attending to cache (dot product + softmax)
     * - **BATCHED_DECODE**: Multiple sequences, each decoding one token
     * - **CHUNKED_PREFILL**: Large prompt split into chunks (for memory limits)
     *
     * Kernels use this enum for internal dispatch to specialized implementations.
     */
    enum class AttentionMode
    {
        PREFILL,        ///< seq_len > 1, kv_len == seq_len (batch GEMM path)
        DECODE,         ///< seq_len == 1, single sequence (dot product path)
        BATCHED_DECODE, ///< batch_size > 1, seq_len == 1 (parallel decode)
        CHUNKED_PREFILL ///< seq_len > 1, kv_len > seq_len (incremental prefill)
    };

    /**
     * @brief Detect attention mode from dimensions
     *
     * Used by kernels to dispatch to optimized implementations.
     *
     * @param batch_size Number of sequences
     * @param seq_len Query sequence length (new tokens)
     * @param kv_len Key/Value length (total cached + new tokens)
     * @return Detected AttentionMode
     *
     * Logic:
     * - batch_size > 1 && seq_len == 1 → BATCHED_DECODE
     * - seq_len == 1 → DECODE
     * - seq_len < kv_len → CHUNKED_PREFILL
     * - otherwise → PREFILL
     */
    inline AttentionMode detect_attention_mode(int batch_size, int seq_len, int kv_len)
    {
        if (batch_size > 1 && seq_len == 1)
            return AttentionMode::BATCHED_DECODE;
        if (seq_len == 1)
            return AttentionMode::DECODE;
        if (seq_len < kv_len)
            return AttentionMode::CHUNKED_PREFILL;
        return AttentionMode::PREFILL;
    }

    /**
     * @brief Get string name for AttentionMode (for logging)
     */
    inline const char *attention_mode_name(AttentionMode mode)
    {
        switch (mode)
        {
        case AttentionMode::PREFILL:
            return "PREFILL";
        case AttentionMode::DECODE:
            return "DECODE";
        case AttentionMode::BATCHED_DECODE:
            return "BATCHED_DECODE";
        case AttentionMode::CHUNKED_PREFILL:
            return "CHUNKED_PREFILL";
        default:
            return "UNKNOWN";
        }
    }

    /**
     * @brief Attention computation kernel interface
     *
     * Computes scaled dot-product attention with optional causal masking:
     *   output = softmax(Q @ K^T / sqrt(d_k) + mask) @ V
     *
     * Supports:
     * - Grouped Query Attention (GQA): n_heads != n_kv_heads
     * - Multi-Query Attention (MQA): n_kv_heads == 1
     * - Causal masking with optional sliding window
     * - Multiple activation precisions via typed implementations
     *
     * Implementations:
     * - CPUAttentionKernelT<Precision>: Precision-enum based kernel
     */
    class ITensorAttention : public ITensorKernel
    {
    public:
        /**
         * @brief Compute attention using tensor objects with automatic type dispatch
         *
         * Inspects Q/K/V/output tensor native_type() and dispatches to the appropriate
         * typed method (compute, compute_batch, compute_q8_1, compute_batch_q8_1).
         *
         * @param Q Query tensor [batch_size * seq_len, n_heads * head_dim]
         * @param K Key tensor [batch_size * kv_len, n_kv_heads * head_dim]
         * @param V Value tensor [batch_size * kv_len, n_kv_heads * head_dim]
         * @param output Output tensor [batch_size * seq_len, n_heads * head_dim]
         * @param batch_size Batch size (1 for single sequence)
         * @param seq_len Query sequence length
         * @param kv_len Key/value sequence length (may differ from seq_len in decode)
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of key/value heads (GQA: n_heads % n_kv_heads == 0)
         * @param head_dim Dimension per head
         * @param causal Apply causal (lower-triangular) masking
         * @param window_size Sliding window size (-1 = disabled)
         * @param workspace_scores Workspace for attention scores
         * @param workspace_mask Pre-built attention mask or nullptr
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @param head_start First query head to compute (0-indexed, default 0)
         * @param local_n_heads Number of query heads to compute (-1 = all)
         * @param local_n_kv_heads Number of KV heads for this slice (-1 = all)
         * @param execution_policy Capture-stable physical prefill policy. The
         *        backend must either implement the requested axis exactly or
         *        reject it; silently substituting another path is forbidden.
         * @param kv_logical_view Logical-to-physical row mapping when K/V are
         *        direct ring-cache tensors. The default denotes contiguous K/V.
         * @return true on success, false on failure or unsupported type combination
         *
         * @note Default returns false. Subclasses should override with type-aware dispatch.
         *
         * Tensor Parallelism Usage:
         * When distributing attention across ranks, each rank computes a subset of heads:
         *   Rank 0: head_start=0, local_n_heads=n_heads/2
         *   Rank 1: head_start=n_heads/2, local_n_heads=n_heads/2
         *
         * The output tensor is indexed as output[seq, head, dim], so each rank writes
         * to output[:, head_start:head_start+local_n_heads, :]. After computation,
         * an AllGather is needed to combine results (handled by caller).
         *
         * Note: Uses ITensor* (not TensorBase*) to support both CPU tensors and GPU
         * tensor wrappers (e.g., GpuTensorView from KV cache). Implementations extract
         * GPU pointers via gpu_data_ptr() or CPU data via dynamic_cast to TensorBase.
         *
         * @note This is the PRIMARY attention interface. All implementations must provide this.
         */
        virtual bool compute_tensor(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            ITensor *output,
            int batch_size,
            int seq_len,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal = false,
            int window_size = -1,
            ITensor *workspace_scores = nullptr,
            ITensor *workspace_mask = nullptr,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,        ///< First query head (TP slice start)
            int local_n_heads = -1,    ///< Number of query heads (-1 = all)
            int local_n_kv_heads = -1, ///< Number of KV heads (-1 = all)
            int gqa_n_rep = 0,         ///< Global GQA repetition factor (0 = auto from n_heads/n_kv_heads)
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView &kv_logical_view = {})
            = 0;

        /**
         * @brief Compute MTP verifier rows through a grouped decode-equivalent path.
         *
         * The verifier input contains M compact rows (production M=2..15)
         * appended after an existing prefix in the KV cache. The implementation
         * must compute every row as if serial decode had processed rows
         * `[0, M)` one at a time, including causal visibility:
         *
         * - row 0 may attend through `base_kv_len + 1`
         * - row 1 may attend through `base_kv_len + 2`
         * - ...
         *
         * This is a performance contract, not merely a correctness contract.
         * Implementations must not hide M ordinary one-token `compute_tensor()`
         * calls behind this method. Unsupported backends should return false so
         * stages can fail closed instead of silently taking a serial oracle path.
         */
        virtual bool compute_verifier_rows_decode_equivalent(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            ITensor *output,
            int verifier_rows,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size = -1,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionKVLogicalView &kv_logical_view = {},
            const attention::AttentionExecutionPolicy &execution_policy = {})
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)output;
            (void)verifier_rows;
            (void)kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)mpi_ctx;
            (void)device_idx;
            (void)head_start;
            (void)gqa_n_rep;
            (void)kv_logical_view;
            (void)execution_policy;
            return false;
        }

        /**
         * @brief Compute one CPU decode row through a POOLED paged snapshot (P2).
         *
         * The pooled snapshot is the table's immutable publication for one
         * request; this entry computes attention against the snapshot pages
         * directly (no contiguous adapter, no full-history gather). Default
         * fails closed: a backend without the pooled entry refuses rather than
         * silently substituting another path (plan P2 exit).
         * @return True on success; false on unsupported backend (never a
         * silent ring-cache substitution).
         */
        virtual bool compute_pooled_snapshot_decoder(
            const ITensor *Q, const PagedKVReadView &paged_view,
            ITensor *output, int n_heads, int n_kv_heads, int head_dim,
            bool causal, int window_size, int position_offset, int head_start,
            int gqa_n_rep, const attention::AttentionExecutionPolicy &policy)
        {
            (void)Q;
            (void)paged_view;
            (void)output;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)position_offset;
            (void)head_start;
            (void)gqa_n_rep;
            (void)policy;
            return false;
        }

        /**
         * @brief Compute grouped pooled decode rows, one per request (P2).
         *
         * A grouped pooled decode graph carries N live requests in ONE forward:
         * each row r owns its own pooled publication. This entry consumes the
         * whole per-request paged-view descriptor set through one grouped API
         * and preserves each request's ordinary serial-decode math (design
         * §13.2 "ordinary grouped decode remains genuinely grouped"). Row-local
         * internal loops inside the implementation are allowed; calling
         * `compute_pooled_snapshot_decoder()` once per request at the stage
         * layer is NOT — it would turn the production graph into a row-replay
         * loop crossing the polymorphic dispatch path per request.
         *
         * @param Q Row-major query tensor `[request_count * rows, q_dim]`: the new rows of one request
         *        after those of the other. Every request has the same number of new rows.
         * @param paged_views One exact pooled paged view per request (distinct
         *        publications; never the same view twice).
         * @param positions Position of the first new row of each request; its view ends with the last one.
         * @param output Row-major output tensor matching @p Q.
         * @return true only when the grouped pooled implementation executed.
         */
        virtual bool compute_pooled_request_batch_decoder(
            const ITensor *Q, const PagedKVReadView *const *paged_views,
            const int *positions, ITensor *output, int request_count,
            int n_heads, int n_kv_heads, int head_dim, bool causal,
            int window_size, int head_start, int gqa_n_rep,
            const attention::AttentionExecutionPolicy &policy)
        {
            (void)Q;
            (void)paged_views;
            (void)positions;
            (void)output;
            (void)request_count;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)head_start;
            (void)gqa_n_rep;
            (void)policy;
            return false;
        }

        /**
         * @brief Compute independent request-batched decode rows from per-request KV views.
         *
         * A request batch does not share one contiguous KV history: request
         * `r` owns `K_by_request[r]`, `V_by_request[r]`, and `kv_lens[r]`.
         * Implementations must consume the whole descriptor set through one
         * grouped API and preserve each request's ordinary serial-decode math.
         * Calling `compute_tensor()` once per request at the stage layer is not
         * a valid implementation because it turns the production graph into a
         * row-replay loop and repeatedly crosses the polymorphic dispatch path.
         *
         * CPU implementations may share their internal tiled decode primitive
         * across requests. GPU backends use their resident, fixed-stride cache
         * views and do not currently need this host descriptor contract.
         *
         * @param Q Row-major query tensor `[request_count * query_rows, q_dim]`.
         * @param K_by_request One logical K history tensor per request.
         * @param V_by_request One logical V history tensor per request.
         * @param kv_lens Logical KV row count for each request tensor.
         * @param kv_logical_views Per-request mapping from logical history rows
         *        to each persistent native ring tensor. This array is mandatory:
         *        callers use an all-zero element for a compact tensor rather
         *        than omitting ownership information.
         * @param output Row-major output tensor matching @p Q.
         * @return true only when the grouped implementation executed.
         */
        virtual bool compute_request_batch_decode_equivalent(
            const ITensor *Q,
            const ITensor *const *K_by_request,
            const ITensor *const *V_by_request,
            const int *kv_lens,
            ITensor *output,
            int request_count,
            int query_rows,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size = -1,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {},
            const attention::AttentionKVLogicalView *kv_logical_views = nullptr)
        {
            (void)Q;
            (void)K_by_request;
            (void)V_by_request;
            (void)kv_lens;
            (void)output;
            (void)request_count;
            (void)query_rows;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)mpi_ctx;
            (void)device_idx;
            (void)head_start;
            (void)gqa_n_rep;
            (void)execution_policy;
            (void)kv_logical_views;
            return false;
        }

        /**
         * @brief Compute independent GPU request rows from one fixed-stride KV view.
         *
         * GPU ring caches own independent allocations and live sequence counts for
         * every request.  Before attention, the cache gather stage materializes
         * those allocations as one device-resident tensor with layout
         * `[request_count, max_kv_len, kv_width]`.  This method is the matching
         * grouped attention contract: each request reads only the prefix named by
         * its canonical device count while the backend launches one grouped phase
         * grid and one grouped reduction grid.
         *
         * `query_rows` permits a compact verifier span for every request.  The
         * device count is the post-append count for that request, so row `q` sees
         * `post_append_count - (query_rows - 1 - q)` cache positions.  This is the
         * same visibility sequence produced by serial one-token decode.
         *
         * This is a production economy contract.  Implementations must not copy
         * counts to the host, launch one attention operation per request, or call
         * the scalar `compute_tensor()` entry point in a loop.  Unsupported
         * backends return false and the graph fails closed.
         *
         * @param Q FP32 query rows in request-major order.
         * @param K Fixed-stride device K view produced by the GPU KV cache.
         * @param V Fixed-stride device V view produced by the GPU KV cache.
         * @param post_append_cached_tokens_device Contiguous device counts for
         *        the request range, one INT32 value per request.
         * @param output FP32 output rows matching @p Q.
         * @param request_count Number of independent request cache banks.
         * @param query_rows Number of consecutive decode rows per request.
         * @param max_kv_len Physical row stride of each gathered request bank.
         * @return true only when the grouped device implementation executed.
         */
        virtual bool compute_device_request_batch_decode_equivalent(
            const ITensor *Q,
            const ITensor *K,
            const ITensor *V,
            const int *post_append_cached_tokens_device,
            ITensor *output,
            int request_count,
            int query_rows,
            int max_kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal,
            int window_size = -1,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int head_start = 0,
            int gqa_n_rep = 0,
            const attention::AttentionExecutionPolicy &execution_policy = {})
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)post_append_cached_tokens_device;
            (void)output;
            (void)request_count;
            (void)query_rows;
            (void)max_kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)window_size;
            (void)mpi_ctx;
            (void)device_idx;
            (void)head_start;
            (void)gqa_n_rep;
            (void)execution_policy;
            return false;
        }

        /**
         * @brief Establish explicit attention geometry for the next execution.
         *
         * Graph-captured GPU attention reads AttentionDeviceParams exclusively
         * from device memory. GPU implementations therefore enqueue a tiny
         * stream-ordered device writer; they must not maintain a host mirror or
         * record H2D parameter nodes. CPU implementations may retain ordinary
         * scalar control state because they do not own a device replay graph.
         *
         * @param kv_len Number of cached tokens (including tokens to be appended this step)
         * @param position_offset Position offset for the current decode step
         */
        virtual void setDynamicAttnParams(int kv_len, int position_offset)
        {
            (void)kv_len;
            (void)position_offset;
        }

        virtual void setDynamicAttnParams(int kv_len, int position_offset, int query_rows)
        {
            (void)query_rows;
            setDynamicAttnParams(kv_len, position_offset);
        }

        /**
         * @brief Prepare device-side attention params before graph capture/replay.
         *
         * Backends with graph-captured attention update their device-resident
         * scalar params on the explicit execution stream before capture or graph
         * launch. The default delegates to the scalar setter for non-GPU
         * implementations; graph-capable GPU backends override this contract.
         */
        virtual bool prepareDynamicAttnParams(
            int kv_len,
            int position_offset,
            int query_rows,
            void *stream,
            int kv_stride = -1)
        {
            (void)stream;
            (void)kv_stride;
            setDynamicAttnParams(kv_len, position_offset, query_rows);
            return true;
        }

        /**
         * @brief Prepare attention params from device-owned sequence metadata.
         *
         * This graph-capturable path is used when the KV cache owns the live
         * token count on device. Implementations should enqueue a small kernel
         * on @p stream that derives AttentionDeviceParams from
         * @p post_append_cached_tokens_device after the KV append stage has
         * advanced the cache count. The default returns false so unsupported
         * backends fail hard instead of silently falling back to host-owned
         * scalar uploads.
         *
         * @param post_append_cached_tokens_device Device pointer to the current
         *        cached-token count for this layer/sequence after append.
         * @param seq_len Logical query row count for this attention stage.
         * @param query_rows Number of row-local dynamic attention params needed.
         * @param stream Explicit non-null backend stream.
         * @param kv_stride Stable positive physical request-major K/V row
         *        capacity. This value is mandatory because the live count is a
         *        device pointer and cannot safely determine host launch shape.
         * @param active_query_rows_device Optional device INT32 logical width.
         *        When non-null, @p seq_len and @p query_rows remain immutable
         *        physical launch geometry while this scalar determines which
         *        leading rows may observe and publish serial-equivalent state.
         * @param prefill_capture Immutable physical prefill geometry and policy.
         *        CUDA uses this before the parameter producer to establish native
         *        device-controlled graph branching. An empty value is valid for
         *        decode/grouped calls that do not construct a prefill graph.
         * @param device_ring_head Optional device-owned next-write position for
         *        a direct physical ring view. Null names contiguous K/V.
         * @param ring_capacity Positive ring modulus when @p device_ring_head
         *        is supplied; zero is required for contiguous K/V.
         */
        virtual bool prepareDynamicAttnParamsFromDeviceSequenceState(
            const int *post_append_cached_tokens_device,
            int seq_len,
            int query_rows,
            void *stream,
            int kv_stride,
            const int *active_query_rows_device = nullptr,
            const attention::AttentionPrefillCaptureGeometry &prefill_capture = {},
            const int *device_ring_head = nullptr,
            int ring_capacity = 0)
        {
            (void)post_append_cached_tokens_device;
            (void)seq_len;
            (void)query_rows;
            (void)stream;
            (void)kv_stride;
            (void)active_query_rows_device;
            (void)prefill_capture;
            (void)device_ring_head;
            (void)ring_capacity;
            return false;
        }
    };

    // =========================================================================
    // Forward Declarations for Fused Attention
    // =========================================================================

    namespace gemm
    {
        struct QuantisedPackedWeights;
    }

    // =========================================================================
    // ITensorFusedAttentionWo - Fused Attention + Wo Projection Interface
    // =========================================================================

    /**
     * @brief Parameters for fused attention + Wo projection + residual add
     *
     * This struct bundles all parameters for a fully-fused attention block that
     * combines:
     * 1. Q×K^T → attention scores (INT32 or FP32 domain)
     * 2. Softmax → attention weights
     * 3. Weights×V → attention context
     * 4. Context×Wo → output projection
     * 5. Output + residual → final output
     *
     * Design Goals:
     * - **Register-resident intermediate values**: No round-trip to memory between steps
     * - **Integer-domain pipeline**: Q16_1 implementation keeps everything in INT32
     * - **Flexible I/O**: Supports various quantized formats (Q16_1, Q8_1, FP32)
     *
     * Execution paths (determined by implementation):
     * - **Flash Decode** (seq_len_q=1): Single query, full KV, no tiling
     * - **FA2 Prefill** (seq_len_q>1): Batched queries, tiled KV processing
     *
     * @note Q, K, V use Q16BlockPtr for type-safe access to quantized blocks.
     *       Residual pointers are typed as Q16_1Block* (always 32-element blocks).
     */
    struct FusedAttentionWoParams
    {
        // ============== Attention tensors (Q16_1 blocks, type-safe) ==============

        Q16BlockPtr Q; ///< Query tensor [seq_len_q × n_heads × head_dim]
        Q16BlockPtr K; ///< Key tensor [kv_len × n_kv_heads × head_dim]
        Q16BlockPtr V; ///< Value tensor [kv_len × n_kv_heads × head_dim]

        // ============== Wo projection weights ==============

        /**
         * @brief VNNI-packed Wo weights for VPDPWSSD (INT16×INT16→INT32)
         *
         * Created from Q8_1 via KernelFactory::ensurePackedWeightsInTensorCache()
         * For FP32 implementations, this may be nullptr (use FP32 Wo instead)
         */
        const gemm::QuantisedPackedWeights *Wo_packed = nullptr;

        /**
         * @brief FP32 Wo weights [d_model × d_model] for FP32 implementations
         *
         * Used when Wo_packed is nullptr (pure FP32 path)
         */
        const float *Wo_fp32 = nullptr;

        // ============== Residual tensors (32-element Q16_1Block, typed) ==============

        const Q16_1Block *residual_in = nullptr; ///< Input residual [seq_len_q × d_model]
        Q16_1Block *residual_out = nullptr;      ///< Output residual [seq_len_q × d_model]
                                                 ///< Can be same as residual_in for in-place

        // ============== Dimensions ==============

        int seq_len_q = 0;  ///< Number of query positions
        int kv_len = 0;     ///< Number of KV positions (cache length)
        int n_heads = 0;    ///< Number of query heads
        int n_kv_heads = 0; ///< Number of KV heads (for GQA/MQA)
        int head_dim = 0;   ///< Dimension per head (typically 64 or 128)
        int d_model = 0;    ///< Model dimension (n_heads * head_dim)

        // ============== KV Cache Layout ==============

        /**
         * @brief Stride in positions between consecutive KV heads
         *
         * For HEAD_MAJOR sparse cache: max_seq_len (sparse allocation)
         * For dense/transposed data: kv_len (packed)
         * If 0, defaults to kv_len (dense layout assumption)
         */
        int kv_head_stride = 0;

        // ============== Attention configuration ==============

        float scale = 0.0f;      ///< 1/sqrt(head_dim), auto-computed if 0
        bool causal = true;      ///< Apply causal masking
        int position_offset = 0; ///< Position offset for causal mask (decode)
        int window_size = -1;    ///< Sliding window size (-1 = disabled)

        // ============== Tiling parameters (for FA2 prefill) ==============

        int Bc = 256; ///< KV tile size for FA2 prefill (ignored for decode)
        int Br = 16;  ///< Query tile size for FA2 prefill

        // ============== Snapshot/Debug buffers ==============

        /**
         * @brief Optional FP32 buffer for attention scores snapshot
         *
         * If non-null, attention scores (Q×K^T × scale) will be dequantized
         * to FP32 and stored here [seq_len_q × n_heads × kv_len]
         * for debugging/parity testing.
         */
        float *scores_snapshot = nullptr;

        /**
         * @brief Optional FP32 buffer for attention context snapshot
         *
         * If non-null, context (softmax × V) will be dequantized to FP32
         * and stored here [seq_len_q × n_heads × head_dim]
         * before Wo projection.
         */
        float *context_snapshot = nullptr;

        /**
         * @brief Optional FP32 buffer for Wo projection output snapshot
         *
         * If non-null, Wo output will be dequantized to FP32
         * and stored here [seq_len_q × d_model]
         * before residual add.
         */
        float *wo_output_snapshot = nullptr;

        /**
         * @brief Optional FP32 buffer for attention residual output snapshot
         *
         * If non-null, the final output (after residual add) will be
         * dequantized to FP32 and stored here [seq_len_q × d_model].
         * Corresponds to ATTENTION_RESIDUAL in the FP32 pipeline.
         */
        float *attention_residual_snapshot = nullptr;

        // ============== HybridQ16 K Precision Fix: Per-head scales ==============

        /**
         * @brief Per-head dynamic scales for Q vectors (HybridQ16 K precision fix)
         *
         * For HybridQ16 mode where Q uses fixed kv_cache_scale, this is nullptr.
         * For future dynamic-scale Q support, this would be [seq_len_q * n_heads].
         * Shape: [seq_len_q * n_heads] when non-null
         */
        const float *q_head_scales = nullptr;

        /**
         * @brief Per-head dynamic scales for K vectors (HybridQ16 K precision fix)
         *
         * When GEMM outputs K as Q16_1 (instead of Q8_1) and RoPE uses dynamic
         * per-head scale, these scales must be provided to the attention kernel
         * for correct Q×K^T computation.
         *
         * Shape: [kv_len * n_kv_heads] when non-null
         * - For prefill: [seq_len * n_kv_heads] with fresh K vectors
         * - For decode: scales are stored in KV cache alongside K data
         *
         * When nullptr, K is assumed to have fixed kv_cache_scale (standard HybridQ16).
         */
        const float *k_head_scales = nullptr;

        // ============== Optional debug metadata ==============

        /**
         * @brief Layer index for debug/snapshot correlation
         *
         * Not required for kernel correctness. When set, debug instrumentation can
         * gate dumps to a specific layer to keep logs manageable.
         */
        int layer_idx = -1;

        // ============== Helper methods ==============

        /**
         * @brief Get the attention scale (auto-compute if not set)
         */
        float get_scale() const
        {
            if (scale > 0.0f)
                return scale;
            return 1.0f / std::sqrt(static_cast<float>(head_dim));
        }

        /**
         * @brief Check if this is a decode pass (single query token)
         */
        bool is_decode() const { return seq_len_q == 1; }

        /**
         * @brief Get the KV head index for a given query head (GQA mapping)
         */
        int get_kv_head(int query_head) const
        {
            if (n_kv_heads == n_heads)
                return query_head;
            return query_head / (n_heads / n_kv_heads);
        }

        /**
         * @brief Get the block size from Q tensor (Q/K/V must use same block size)
         */
        Q16BlockSize block_size() const { return Q.block_size; }

        /**
         * @brief Validate that Q, K, V all have the same block size
         */
        bool validate_block_sizes() const
        {
            if (Q.empty() || K.empty() || V.empty())
                return false;
            return Q.block_size == K.block_size && K.block_size == V.block_size;
        }

        /**
         * @brief Get blocks per row for attention computation
         */
        int blocks_per_row() const
        {
            int bs = static_cast<int>(Q.block_size);
            return (head_dim + bs - 1) / bs;
        }
    };

    /**
     * @brief Interface for fused attention + Wo projection + residual kernels
     *
     * This interface is designed for high-performance fused attention kernels
     * that combine the entire attention block (QKV → softmax → context → Wo → residual)
     * into a single kernel call, maximizing register utilization.
     *
     * Primary use case: **Integer-domain Q16_1 attention**
     * - Q×K^T → INT32 scores
     * - Exp2FixedSoftmax → INT16 weights
     * - Weights×V → INT32 context accumulators
     * - Context×Wo (VPDPWSSD) → INT32 → Q16_1
     * - Q16_1 + Q16_1 residual → Q16_1 output
     *
     * The interface also supports FP32 implementations for reference/fallback.
     *
     * **Why separate from ITensorAttention?**
     * ITensorAttention outputs attention context only. This interface outputs
     * the full attention block result (after Wo and residual), enabling:
     * - Register-resident Wo projection (no context materialize to memory)
     * - Native quantized residual add (no FP32 conversion)
     * - Single kernel launch for entire attention block
     *
     * Implementations:
     * - Q16FusedAttentionRef: Scalar C++ reference (for testing/debugging)
     * - Q16FusedAttentionJit: AVX512 JIT (production)
     * - FP32FusedAttentionRef: FP32 fallback (parity testing)
     */
    class ITensorFusedAttentionWo : public ITensorKernel
    {
    public:
        /**
         * @brief Execute fused attention + Wo + residual
         *
         * Dispatches to decode or prefill path based on params.seq_len_q.
         *
         * @param params Complete parameter struct (see FusedAttentionWoParams)
         * @param mpi_ctx MPI context for distributed execution (optional)
         * @param device_idx Device index (-1 = CPU)
         * @return true on success, false on validation/execution error
         *
         * @note This is the primary entry point. Implementations may override
         *       compute_decode() and compute_prefill() for path-specific optimizations.
         */
        virtual bool compute(
            const FusedAttentionWoParams &params,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1) = 0;

        /**
         * @brief Execute fused attention for decode (single query token)
         *
         * Optimized for autoregressive token generation:
         * - Single query against full KV cache
         * - Parallel over KV positions, no tiling
         * - Latency-optimized
         *
         * @param params Parameters (must have seq_len_q == 1)
         * @param mpi_ctx MPI context
         * @param device_idx Device index
         * @return true on success
         *
         * Default: calls compute(params, mpi_ctx, device_idx) with validation
         */
        virtual bool compute_decode(
            const FusedAttentionWoParams &params,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            if (params.seq_len_q != 1)
                return false;
            return compute(params, mpi_ctx, device_idx);
        }

        /**
         * @brief Execute fused attention for prefill (multiple query tokens)
         *
         * Optimized for prompt processing:
         * - Batched queries with tiled KV processing
         * - Throughput-optimized (FA2 algorithm)
         *
         * @param params Parameters (typically seq_len_q > 1)
         * @param mpi_ctx MPI context
         * @param device_idx Device index
         * @return true on success
         *
         * Default: calls compute(params, mpi_ctx, device_idx) with validation
         */
        virtual bool compute_prefill(
            const FusedAttentionWoParams &params,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            if (params.seq_len_q < 1)
                return false;
            return compute(params, mpi_ctx, device_idx);
        }

        /**
         * @brief Execute using TensorBase objects with automatic type dispatch
         *
         * Inspects tensor native_type() and constructs appropriate params.
         * This is the type-safe interface for stages that don't know the
         * concrete tensor format.
         *
         * @param Q Query tensor [seq_len_q × n_heads × head_dim]
         * @param K Key tensor [kv_len × n_kv_heads × head_dim]
         * @param V Value tensor [kv_len × n_kv_heads × head_dim]
         * @param Wo_tensor Wo weight tensor (for extracting packed weights or FP32 data)
         * @param residual_in Input residual tensor [seq_len_q × d_model]
         * @param residual_out Output residual tensor [seq_len_q × d_model]
         * @param seq_len_q Query sequence length
         * @param kv_len KV sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param causal Apply causal masking
         * @param position_offset Position offset for decode
         * @param scores_snapshot Optional FP32 buffer for scores
         * @param context_snapshot Optional FP32 buffer for context
         * @param wo_output_snapshot Optional FP32 buffer for Wo output
         * @param mpi_ctx MPI context
         * @param device_idx Device index
         * @return true on success, false if tensor types not supported
         */
        virtual bool compute_tensor(
            const TensorBase *Q,
            const TensorBase *K,
            const TensorBase *V,
            const TensorBase *Wo_tensor,
            const TensorBase *residual_in,
            TensorBase *residual_out,
            int seq_len_q,
            int kv_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            bool causal = true,
            int position_offset = 0,
            float *scores_snapshot = nullptr,
            float *context_snapshot = nullptr,
            float *wo_output_snapshot = nullptr,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            // Default: not supported (subclasses override with type-aware dispatch)
            (void)Q;
            (void)K;
            (void)V;
            (void)Wo_tensor;
            (void)residual_in;
            (void)residual_out;
            (void)seq_len_q;
            (void)kv_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)causal;
            (void)position_offset;
            (void)scores_snapshot;
            (void)context_snapshot;
            (void)wo_output_snapshot;
            (void)mpi_ctx;
            (void)device_idx;
            return false;
        }

        /**
         * @brief Get input precision format supported by this kernel
         *
         * Returns the activation precision this kernel expects for Q/K/V inputs.
         * Used by stages to verify tensor format compatibility.
         */
        virtual ActivationFormat input_format() const = 0;

        /**
         * @brief Get output precision format produced by this kernel
         *
         * Returns the activation precision of the residual output.
         */
        virtual ActivationFormat output_format() const = 0;

        /**
         * @brief Check if this kernel requires VNNI-packed Wo weights
         *
         * @return true if Wo_packed must be provided, false if Wo_fp32 is used
         */
        virtual bool requires_packed_wo() const = 0;
    };

    /**
     * @brief Interface for fused Gate/Up projection GEMM (FFN)
     *
     * Performs two concurrent GEMM operations for SwiGLU FFN:
     * gate = input × W_gate [m, n_intermediate]
     * up   = input × W_up   [m, n_intermediate]
     *
     * These outputs are then used by SwiGLU: output = gate * silu(up)
     *
     * This interface wraps two ITensorGemm kernels internally, providing
     * a unified interface for the FusedGateUpGEMMStage.
     *
     * Workspace Support:
     * This interface also inherits IWorkspaceConsumer to forward workspace
     * binding to the underlying GEMM kernels (required for ROCm kernels).
     */
    class ITensorFusedGateUpGemm : public ITensorKernel, public IWorkspaceConsumer
    {
    public:
        /**
         * @brief Provision persistent resources for the two-projection capture.
         *
         * Adapters backed by ITensorGemm kernels forward this to both child
         * kernels. CPU implementations may retain the default validation-only
         * behavior because they do not own GPU graph resources.
         */
        virtual bool prepareFusedProjectionGraphCapture(
            size_t projection_count)
        {
            return projection_count == 2;
        }

        /**
         * @brief Execute fused Gate/Up GEMM with tensor inputs/outputs
         *
         * @param input Input activations tensor [m, k]
         * @param output_gate Gate output buffer [m, n_gate]
         * @param output_up Up output buffer [m, n_up]
         * @param m Batch size (rows)
         * @param k Input dimension
         * @param n_gate Gate output dimension (n_intermediate)
         * @param n_up Up output dimension (should equal n_gate)
         * @param ctx Device context (optional)
         * @param device_idx Device index for kernel execution
         * @return true on success
         */
        virtual bool execute(
            const TensorBase *input,
            TensorBase *output_gate,
            TensorBase *output_up,
            int m, int k, int n_gate, int n_up,
            IDeviceContext *ctx = nullptr,
            int device_idx = -1) = 0;

        /**
         * @brief Execute fused Gate/Up GEMM with bias tensors
         *
         * @param input Input activations tensor [m, k]
         * @param output_gate Gate output buffer [m, n_gate]
         * @param output_up Up output buffer [m, n_up]
         * @param bias_gate Optional bias tensor for gate projection (nullptr if none)
         * @param bias_up Optional bias tensor for up projection (nullptr if none)
         * @param m Batch size (rows)
         * @param k Input dimension
         * @param n_gate Gate output dimension
         * @param n_up Up output dimension
         * @param ctx Device context (optional)
         * @param device_idx Device index
         * @return true on success
         */
        virtual bool execute_with_bias(
            const TensorBase *input,
            TensorBase *output_gate,
            TensorBase *output_up,
            const TensorBase *bias_gate,
            const TensorBase *bias_up,
            int m, int k, int n_gate, int n_up,
            IDeviceContext *ctx = nullptr,
            int device_idx = -1) = 0;
    };

    /**
     * @brief Interface for fused QKV projection GEMM
     *
     * Performs three concurrent GEMM operations for Q, K, V projections:
     * Q = input × Wq [m, n_q]
     * K = input × Wk [m, n_k]
     * V = input × Wv [m, n_v]
     *
     * Supports both FP32 and Q8_1 input activations, with mixed-precision
     * output (Q8_1 for Q/V, Q16_1 for K in HybridQ16 mode).
     *
     * Key benefits:
     * - Single activation quantization shared across all three GEMMs
     * - Better cache locality (input stays hot across projections)
     * - Native support for mixed-precision K output (Q16_1 for precision)
     */
    class ITensorFusedQKVGemm : public ITensorKernel
    {
    public:
        /**
         * @brief Execute fused QKV GEMM with FP32 input
         *
         * @param input_fp32 Input activations [m, k]
         * @param output_q Q output buffer (Q8_1Block* or float*)
         * @param output_k K output buffer (Q16_1Block* for mixed mode, or Q8_1Block*)
         * @param output_v V output buffer (Q8_1Block* or float*)
         * @param bias_q Q bias tensor (optional, nullptr if none)
         * @param bias_k K bias tensor (optional)
         * @param bias_v V bias tensor (optional)
         * @param m Batch size (rows)
         * @param n_q Q output columns
         * @param n_k K output columns
         * @param k Input/weight inner dimension
         * @param k_block_size Block size for K quantization (32, 64, or 128)
         * @return true on success
         */
        virtual bool execute_fp32(
            const float *input_fp32,
            void *output_q,
            void *output_k,
            void *output_v,
            const TensorBase *bias_q,
            const TensorBase *bias_k,
            const TensorBase *bias_v,
            int m, int n_q, int n_k, int k,
            int k_block_size = 64) = 0;

        /**
         * @brief Execute fused QKV GEMM with Q8_1 input
         *
         * @param input_q8_1 Pre-quantized input [m, k] as Q8_1 blocks
         * @param output_q Q output buffer (Q8_1Block*)
         * @param output_k K output buffer (Q16_1Block* for mixed mode)
         * @param output_v V output buffer (Q8_1Block*)
         * @param bias_q Q bias tensor (optional)
         * @param bias_k K bias tensor (optional)
         * @param bias_v V bias tensor (optional)
         * @param m Batch size (rows)
         * @param n_q Q output columns
         * @param n_k K output columns
         * @param k Input/weight inner dimension
         * @param k_block_size Block size for K quantization
         * @return true on success
         */
        virtual bool execute_q8_1(
            const Q8_1Block *input_q8_1,
            void *output_q,
            void *output_k,
            void *output_v,
            const TensorBase *bias_q,
            const TensorBase *bias_k,
            const TensorBase *bias_v,
            int m, int n_q, int n_k, int k,
            int k_block_size = 64) = 0;

        /**
         * @brief Execute fused QKV GEMM with Q8_1 input and uniform Q8_1 output
         *
         * @param input_q8_1 Pre-quantized input [m, k] as Q8_1 blocks
         * @param output_q Q output buffer (Q8_1Block*)
         * @param output_k K output buffer (Q8_1Block*)
         * @param output_v V output buffer (Q8_1Block*)
         * @param bias_q Q bias tensor (optional)
         * @param bias_k K bias tensor (optional)
         * @param bias_v V bias tensor (optional)
         * @param m Batch size (rows)
         * @param n_q Q output columns
         * @param n_k K output columns
         * @param k Input/weight inner dimension
         * @return true on success
         */
        virtual bool execute_q8_1_to_q8_1(
            const Q8_1Block *input_q8_1,
            void *output_q,
            void *output_k,
            void *output_v,
            const TensorBase *bias_q,
            const TensorBase *bias_k,
            const TensorBase *bias_v,
            int m, int n_q, int n_k, int k) = 0;
    };

    /**
     * @brief Rotary Positional Embedding (RoPE) kernel
     */
    class ITensorRoPE : public ITensorKernel
    {
    public:
        /**
         * @brief Prepare immutable RoPE state before GPU graph capture.
         *
         * GPU implementations publish the exact `(rotary_dim, rope_theta)`
         * inverse-frequency table on their bound explicit stream and adopt its
         * readiness event. The operation is setup-only: captured execution must
         * consume the resulting device pointer without registry access,
         * allocation, transfer, or lazy initialization. CPU implementations do
         * not need a device publication and therefore use this no-op default.
         *
         * @param rotary_dim Number of head elements rotated by RoPE.
         * @param rope_theta Positive finite RoPE frequency base.
         * @return True when the exact invariant state is ready for capture.
         */
        virtual bool prepareInvariantDeviceState(
            int rotary_dim,
            float rope_theta)
        {
            (void)rotary_dim;
            (void)rope_theta;
            return true;
        }

        /** @brief What apply_attention_input() needs besides the operands of a rotation. */
        struct AttentionInput
        {
            const TensorBase *merged = nullptr;  ///< Rows of [query, gate] for each query head.
            TensorBase *gate = nullptr;
            const TensorBase *q_gamma = nullptr, *k_gamma = nullptr; ///< Norm of one head.
            float eps = 0.0f;
            bool rotates_keys = true;
        };
        /**
         * @brief Split queries and gates, normalize the heads of Q and K, and rotate them, in one kernel.
         *
         * The bytes are those of the four separate steps. Positions come from setDynamicDevicePositionIds().
         * @return False if the kernel does not have this form.
         */
        virtual bool apply_attention_input(const AttentionInput &input, TensorBase *Q, TensorBase *K, int rows, int n_heads, int n_kv_heads,
            int head_dim, float rope_theta, int device_idx, int rotary_dim)
        {
            (void)input; (void)Q; (void)K; (void)rows; (void)n_heads; (void)n_kv_heads;
            (void)head_dim; (void)rope_theta; (void)device_idx; (void)rotary_dim;
            return false;
        }

        /**
         * @brief Apply RoPE to Q8_1 input, output to FP32 (Hybrid mode)
         *
         * This method dequantizes Q8_1 input, applies rotation, and outputs
         * to FP32 WITHOUT requantization. Used in Hybrid activation precision
         * mode to eliminate the dequant→rotate→requant cycle.
         *
         * @param Q_in Q8_1 Q input tensor [seq_len, n_heads * head_dim]
         * @param K_in Q8_1 K input tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param Q_out FP32 Q output tensor [seq_len, n_heads * head_dim]
         * @param K_out FP32 K output tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param position_ids Position indices [seq_len]
         * @param seq_len Sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param rope_theta RoPE frequency base
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success
         */
        virtual bool apply_q8_1_to_fp32(
            TensorBase *Q_in,
            TensorBase *K_in,
            TensorBase *Q_out,
            TensorBase *K_out,
            const int *position_ids,
            int seq_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)Q_in;
            (void)K_in;
            (void)Q_out;
            (void)K_out;
            (void)position_ids;
            (void)seq_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)rope_theta;
            (void)mpi_ctx;
            (void)device_idx;
            return false; // Default: not supported
        }

        /**
         * @brief Apply RoPE to Q8_1 input, output to Q16_1 (HybridQ16 mode)
         *
         * This method dequantizes Q8_1 input, applies rotation, and outputs
         * to Q16_1 (higher precision). Used in HybridQ16 activation precision
         * mode for the Q16 fused attention kernel.
         *
         * Q16_1 output has 256× finer precision than Q8_1, enabling high-accuracy
         * integer attention without FP32 intermediate storage.
         *
         * @param Q_in Q8_1 Q input tensor [seq_len, n_heads * head_dim]
         * @param K_in Q8_1 K input tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param Q_out Q16_1 Q output tensor [seq_len, n_heads * head_dim]
         * @param K_out Q16_1 K output tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param position_ids Position indices [seq_len]
         * @param seq_len Sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param rope_theta RoPE frequency base
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success
         */
        virtual bool apply_q8_1_to_q16_1(
            TensorBase *Q_in,
            TensorBase *K_in,
            TensorBase *Q_out,
            TensorBase *K_out,
            const int *position_ids,
            int seq_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)Q_in;
            (void)K_in;
            (void)Q_out;
            (void)K_out;
            (void)position_ids;
            (void)seq_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)rope_theta;
            (void)mpi_ctx;
            (void)device_idx;
            return false; // Default: not supported
        }

        /**
         * @brief Apply RoPE to Q8_1 input, output to Q16 with per-head scale output
         *
         * Pure integer arithmetic implementation: Q8 fixed-point ratios, Q15 sin/cos,
         * integer rotation without FP32 intermediate storage. Only FP32 used is for
         * computing the output scale.
         *
         * @param Q_in Q8_1 Q input tensor [seq_len, n_heads * head_dim]
         * @param K_in Q8_1 K input tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param Q_out Q16 Q output tensor [seq_len, n_heads * head_dim]
         * @param K_out Q16 K output tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param Q_head_scales Output: per-head Q scales [seq_len * n_heads] or nullptr
         * @param K_head_scales Output: per-head K scales [seq_len * n_kv_heads] or nullptr
         * @param block_size Q16 output block size (32, 64, 128, or 192)
         * @param position_ids Position indices [seq_len]
         * @param seq_len Sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param rope_theta RoPE frequency base
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success
         */
        virtual bool apply_q8_1_to_q16(
            TensorBase *Q_in,
            TensorBase *K_in,
            TensorBase *Q_out,
            TensorBase *K_out,
            float *Q_head_scales,
            float *K_head_scales,
            Q16BlockSize block_size,
            const int *position_ids,
            int seq_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)Q_in;
            (void)K_in;
            (void)Q_out;
            (void)K_out;
            (void)Q_head_scales;
            (void)K_head_scales;
            (void)block_size;
            (void)position_ids;
            (void)seq_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)rope_theta;
            (void)mpi_ctx;
            (void)device_idx;
            return false; // Default: not supported
        }

        /**
         * @brief Apply RoPE to Q8_1 input, output to Q16 with FIXED scale
         *
         * Pure integer arithmetic implementation with fixed output scale.
         * All output Q16 blocks have d = kv_cache_scale / 32767, matching
         * the KV cache quantization scale. This enables true integer attention
         * where Q, K, and V all use identical scales.
         *
         * Algorithm:
         * 1. Compute per-block scale ratios (O(head_dim/32) FP32 ops)
         * 2. Rescale Q8 to fixed scale (pure integer per-element)
         * 3. Apply RoPE rotation (pure integer)
         * 4. Pack to Q16 with fixed d = kv_cache_scale / 32767
         *
         * @param Q_in Q8_1 Q input tensor [seq_len, n_heads * head_dim]
         * @param K_in Q8_1 K input tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param Q_out Q16 Q output tensor [seq_len, n_heads * head_dim]
         * @param K_out Q16 K output tensor [seq_len, n_kv_heads * head_dim] or nullptr
         * @param block_size Q16 output block size (32, 64, 128, or 192)
         * @param position_ids Position indices [seq_len]
         * @param seq_len Sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param rope_theta RoPE frequency base
         * @param kv_cache_scale Fixed scale for all output blocks (e.g., 8.0f)
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success
         */
        virtual bool apply_q8_1_to_q16_fixed_scale(
            TensorBase *Q_in,
            TensorBase *K_in,
            TensorBase *Q_out,
            TensorBase *K_out,
            Q16BlockSize block_size,
            const int *position_ids,
            int seq_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            float kv_cache_scale,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)Q_in;
            (void)K_in;
            (void)Q_out;
            (void)K_out;
            (void)block_size;
            (void)position_ids;
            (void)seq_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)rope_theta;
            (void)kv_cache_scale;
            (void)mpi_ctx;
            (void)device_idx;
            return false; // Default: not supported
        }

        /**
         * @brief Apply RoPE to Q16_1 input, output Q16_1 with dynamic per-head scale
         *
         * This method takes Q16_1 input (with per-block scales from GEMM) and applies
         * RoPE rotation, outputting Q16_1 with potentially different per-head scales.
         * This is used for K projections in HybridQ16 mode where GEMM outputs K as Q16_1
         * to preserve precision (256× finer than Q8_1).
         *
         * For Q: K_in is processed in-place (Q8_1→Q16_1 with fixed scale, same as before)
         * For K: K_in is already Q16_1 from GEMM, apply dynamic-scale RoPE
         *
         * Dynamic Scale Algorithm:
         * 1. Dequantize input Q16_1 to FP32 (per-block scales from GEMM)
         * 2. Apply RoPE rotation (FP32)
         * 3. Find max_abs per head (determines output scale)
         * 4. Requantize to Q16_1 with per-head scale
         * 5. Store per-head scales in K_head_scales for attention
         *
         * @param Q_in Q8_1 Q input tensor [seq_len, n_heads * head_dim]
         * @param K_in Q16_1 K input tensor [seq_len, n_kv_heads * head_dim] (from GEMM!)
         * @param Q_out Q16_1 Q output tensor [seq_len, n_heads * head_dim]
         * @param K_out Q16_1 K output tensor [seq_len, n_kv_heads * head_dim]
         * @param K_head_scales Output: per-head K scales [seq_len * n_kv_heads]
         * @param block_size Q16 block size (64 or 128, matching head_dim)
         * @param position_ids Position indices [seq_len]
         * @param seq_len Sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param rope_theta RoPE frequency base
         * @param q_kv_cache_scale Fixed scale for Q output (same as V/KV cache)
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success
         */
        virtual bool apply_mixed_q8_k16_to_q16(
            TensorBase *Q_in,     // Q8_1 input for Q
            TensorBase *K_in,     // Q16_1 input for K (from GEMM!)
            TensorBase *Q_out,    // Q16_1 output for Q
            TensorBase *K_out,    // Q16_1 output for K
            float *K_head_scales, // Output: per-head K scales [seq_len * n_kv_heads]
            Q16BlockSize block_size,
            const int *position_ids,
            int seq_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            float q_kv_cache_scale, // Fixed scale for Q output
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)Q_in;
            (void)K_in;
            (void)Q_out;
            (void)K_out;
            (void)K_head_scales;
            (void)block_size;
            (void)position_ids;
            (void)seq_len;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)rope_theta;
            (void)q_kv_cache_scale;
            (void)mpi_ctx;
            (void)device_idx;
            return false; // Default: not supported
        }

        /**
         * @brief Apply RoPE using tensor objects with automatic type dispatch
         *
         * Inspects Q/K tensor native_type() and dispatches to the appropriate
         * typed method (apply, apply_bf16, apply_fp16, apply_q8_1).
         *
         * @param Q Query tensor [seq_len, n_heads * head_dim] - modified in-place
         * @param K Key tensor [seq_len, n_kv_heads * head_dim] - modified in-place
         * @param position_ids Position indices [seq_len]
         * @param seq_len Sequence length
         * @param n_heads Number of query heads
         * @param n_kv_heads Number of KV heads
         * @param head_dim Head dimension
         * @param rope_theta RoPE frequency base
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success, false on failure or unsupported type
         *
         * @note Default returns false. Subclasses should override with type-aware dispatch.
         *
         * @note If position_ids is nullptr, positions are computed as (pos_offset + seq_idx)
         *       on the GPU, eliminating the need for host-to-device memory copy.
         *       This is the PREFERRED path for contiguous positions (decode and most prefill).
         *
         * @note This is the PRIMARY RoPE interface. All implementations must provide this.
         *
         * @param rotary_dim Number of dimensions to rotate per head. When 0 (default),
         *        rotates all head_dim dimensions (full RoPE). When < head_dim, only the
         *        first rotary_dim dimensions are rotated (partial RoPE); the remaining
         *        dimensions are left untouched. The stride between heads remains head_dim.
         *        Used by models like Qwen 3.5 where partial_rotary_factor < 1.0.
         */
        virtual bool apply_tensor(
            TensorBase *Q,
            TensorBase *K,
            const int *position_ids,
            int seq_len,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int pos_offset = 0,
            int rotary_dim = 0) = 0;

        /**
         * @brief Apply RoPE to MTP verifier rows using serial-decode-equivalent math.
         *
         * Production MTP verifier graphs process a tiny M=2..4 row block, but
         * the accepted-state publication contract is defined by serial decode:
         * row 0, then row 1, and so on, each at its absolute position.  Backend
         * implementations should provide a grouped kernel entry point for that
         * contract rather than making `RoPEStage` allocate one-row tensors and
         * replay itself.
         *
         * @return true when the backend applied the grouped verifier contract.
         *         The default is fail-closed so callers cannot silently fall
         *         back to non-equivalent prefill math.
         */
        virtual bool apply_verifier_rows_decode_equivalent(
            TensorBase *Q,
            TensorBase *K,
            const int *position_ids,
            int verifier_rows,
            int n_heads,
            int n_kv_heads,
            int head_dim,
            float rope_theta,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1,
            int pos_offset = 0,
            int rotary_dim = 0)
        {
            (void)Q;
            (void)K;
            (void)position_ids;
            (void)verifier_rows;
            (void)n_heads;
            (void)n_kv_heads;
            (void)head_dim;
            (void)rope_theta;
            (void)mpi_ctx;
            (void)device_idx;
            (void)pos_offset;
            (void)rotary_dim;
            return false;
        }

        /**
         * @brief Update the pos_offset stored in device params for graph replay
         *
         * GPU implementations should use this as a pre-capture/pre-replay hook:
         * upload the new value to a workspace-owned device buffer on the explicit
         * stage stream. Captured RoPE execution must not record H2D memcpy nodes.
         *
         * @param pos_offset New position offset for the next decode step
         */
        virtual void setDynamicPosOffset(int pos_offset)
        {
            (void)pos_offset;
        }

        /**
         * @brief Pre-upload explicit position IDs for graph replay.
         *
         * Request-batched speculative sidecars can have rows such as `[N, N]`
         * because each row belongs to a different logical request.  Those rows
         * cannot use the contiguous `pos_offset + row` device-param path.  GPU
         * implementations should copy the host position IDs into their
         * workspace-owned position buffer on the already-bound explicit stream
         * before graph capture/replay starts.  Captured RoPE execution must
         * launch kernels only; it must not record host-to-device copies.
         *
         * @param position_ids Host position IDs for the next replay.
         * @param seq_len Number of valid entries in `position_ids`.
         */
        virtual void setDynamicPositionIds(const int *position_ids, int seq_len)
        {
            (void)position_ids;
            (void)seq_len;
        }

        /**
         * @brief Bind explicit position IDs that already live on the device.
         *
         * This is the no-copy counterpart to setDynamicPositionIds().  Resident
         * MTP continuation publishes per-request position rows in device
         * workspace memory; GPU RoPE implementations should read this pointer
         * directly during graph capture/replay.  Implementations must reject
         * null/default streams before treating the pointer as valid so the
         * producer/consumer ordering can be expressed with explicit events.
         *
         * @param position_ids_device Device pointer to INT32 position IDs.
         * @param seq_len Number of valid entries in `position_ids_device`.
         */
        virtual void setDynamicDevicePositionIds(const void *position_ids_device, int seq_len)
        {
            (void)position_ids_device;
            (void)seq_len;
        }
    };

    /**
     * @brief SwiGLU activation kernel
     */
    class ITensorSwiGLU : public ITensorKernel
    {
    public:
        /**
         * @brief Apply SwiGLU using tensor objects with automatic type dispatch
         *
         * Inspects gate/up/output tensor native_type() and dispatches to the appropriate
         * typed method (apply, apply_bf16, apply_fp16, apply_q8_1).
         *
         * @param gate Gate tensor [rows, cols] (read-only)
         * @param up Up tensor [rows, cols] (read-only)
         * @param output Output tensor [rows, cols]
         * @param rows Number of rows
         * @param cols Number of columns
         * @param add_residual Whether to add residual
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success, false on failure or unsupported type combination
         *
         * @note Default returns false. Subclasses should override with type-aware dispatch.
         *
         * @note This is the PRIMARY SwiGLU interface. All implementations must provide this.
         */
        virtual bool apply_tensor(
            const TensorBase *gate,
            const TensorBase *up,
            TensorBase *output,
            int rows, int cols,
            bool add_residual,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1) = 0;
    };

    /**
     * @brief Residual Add kernel interface
     *
     * Element-wise addition of input and residual tensors.
     * Supports FP32, BF16, FP16 with automatic type dispatch via apply_tensor().
     */
    class ITensorResidualAdd : public ITensorKernel
    {
    public:
        /**
         * @brief Apply residual add using tensor objects with automatic type dispatch
         *
         * Inspects input/residual/output tensor native_type() and dispatches to
         * the appropriate typed method (apply, apply_bf16, apply_fp16).
         *
         * @param input Input tensor
         * @param residual Residual tensor
         * @param output Output tensor
         * @param num_elements Number of elements to process
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success, false on failure or unsupported type
         *
         * @note This is the PRIMARY ResidualAdd interface. All implementations must provide this.
         */
        virtual bool apply_tensor(
            const TensorBase *input,
            const TensorBase *residual,
            TensorBase *output,
            size_t num_elements,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1) = 0;
    };

    /**
     * @brief Embedding lookup kernel
     *
     * Handles embedding table lookup with typed output:
     * - FP32 output: Direct memcpy from embedding table
     * - BF16/FP16 output: Lookup FP32 embeddings, then convert
     * - Q8_1 output: Lookup FP32 embeddings, then quantize to Q8_1 format
     *
     * The embedding table is always FP32 (stored in model weights).
     * Output format is determined by activation precision configuration.
     */
    class ITensorEmbedding : public ITensorKernel
    {
    public:
        /**
         * @brief Apply embedding lookup using tensor objects with automatic type dispatch
         *
         * @param embed_table Embedding table tensor [vocab_size, d_model] (FP32)
         * @param token_ids Token IDs to look up
         * @param num_tokens Number of tokens
         * @param d_model Embedding dimension
         * @param output Output tensor [num_tokens, d_model]
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success, false on failure or unsupported type
         *
         * @note This is the PRIMARY Embedding interface. All implementations must provide this.
         */
        virtual bool apply_tensor(
            const TensorBase *embed_table,
            const int *token_ids,
            int num_tokens,
            int d_model,
            TensorBase *output,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1) = 0;

        /**
         * @brief Provide a model-owned prepared embedding handle for execution.
         *
         * Graph-built GPU paths resolve quantized embedding weights through
         * PreparedWeightStore before graph construction. GPU implementations
         * must reject a missing or mismatched handle instead of repacking host
         * weights in the execution path. FP32 tables may execute directly when
         * the source tensor is already resident on the target device.
         */
        virtual void setPreparedEmbeddingHandle(const PreparedEmbeddingHandle *handle)
        {
            (void)handle;
        }

        /**
         * @brief Update token IDs stored in a graph-safe device-side buffer for replay
         *
         * GPU embedding kernels can override this to copy token IDs from the caller's
         * host buffer into pinned host memory and then into the stable device workspace
         * buffer captured by the decode graph. CPU implementations can keep the default
         * no-op behavior.
         */
        virtual void setDynamicTokenIds(const int *token_ids, int num_tokens)
        {
            (void)token_ids;
            (void)num_tokens;
        }

        /**
         * @brief Use token IDs that already live in device memory.
         *
         * GPU graph paths call this when a previous device-side sampler produced
         * the next token into an arena/workspace buffer. Implementations should
         * make the next apply_tensor() consume `token_ids_device` directly on the
         * bound explicit stream, without uploading host token IDs or touching the
         * CUDA/HIP null stream. CPU kernels keep the default no-op and continue to
         * use setDynamicTokenIds()/apply_tensor() host pointers.
         *
         * @param token_ids_device Device pointer to INT32 token IDs [num_tokens].
         * @param num_tokens Number of token IDs available at the device pointer.
         */
        virtual void setDynamicDeviceTokenIds(const void *token_ids_device, int num_tokens)
        {
            (void)token_ids_device;
            (void)num_tokens;
        }

        /**
         * @brief Bind an optional device-resident live-row count word (`1..num_tokens`) for counted GPU captures.
         * When non-null, GPU embedding kernels embed only rows `[0, *live_rows_device)` with a live-work grid
         * and never read `token_ids_device[live..num_tokens-1]`.
         */
        virtual void setDynamicLiveRowsDevice(const int32_t *live_rows_device)
        {
            (void)live_rows_device;
        }

        /**
         * @brief Set local vocab range for vocab-parallel embedding shards.
         *
         * Local TP runs multiple devices inside one MPI rank, so MPI rank cannot
         * identify the vocabulary shard. CPU implementations use this range to
         * zero tokens outside the local shard before the embedding allreduce.
         */
        virtual void setVocabRange(int vocab_offset, int local_vocab_size)
        {
            (void)vocab_offset;
            (void)local_vocab_size;
        }

        /**
         * @brief Declare whether tokens outside the local vocab range are legal.
         *
         * Vocab-parallel embeddings intentionally return zero rows for tokens
         * owned by another TP participant. A later allreduce sums the one
         * non-zero shard back into the replicated hidden state. GPU kernels use
         * this flag only for host/device-token validation; the actual embedding
         * kernels still enforce the local range and write zeros for misses.
         */
        virtual void setAllowOutOfRangeTokenIds(bool allow)
        {
            (void)allow;
        }
    };

    /**
     * @brief Softmax kernel
     *
     * Computes row-wise softmax normalization with optional causal masking.
     * Typically used for attention score normalization.
     *
     * The modern interface uses apply_tensor() for polymorphic dispatch.
     * Legacy typed methods (apply_bf16, apply_fp16) are retained for
     * backward compatibility but implementations should prefer apply_tensor().
     */
    class ITensorSoftmax : public ITensorKernel
    {
    public:
        /**
         * @brief Apply softmax using tensor objects with automatic type dispatch
         *
         * Modern polymorphic interface. Inspects input/output tensor native_type()
         * and dispatches to the appropriate precision-specific implementation.
         *
         * @param input Input tensor [rows, cols] (any supported precision)
         * @param output Output tensor [rows, cols] (same type as input, may be same buffer for in-place)
         * @param rows Number of rows
         * @param cols Number of columns per row
         * @param use_causal_mask Apply causal (lower-triangular) masking
         * @param scale Pre-softmax scale factor (typically 1/sqrt(d_k) for attention)
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index (-1 = CPU)
         * @return true on success, false on failure or unsupported type
         *
         * @note This is the PRIMARY Softmax interface. All implementations must provide this.
         */
        virtual bool apply_tensor(
            const TensorBase *input,
            TensorBase *output,
            int rows, int cols,
            bool use_causal_mask,
            float scale = 1.0f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1) = 0;
    };

    /**
     * @brief RMS Normalization kernel
     */
    class ITensorRMSNorm : public ITensorKernel
    {
    public:
        /**
         * @brief Apply RMSNorm using tensor objects with automatic type dispatch
         *
         * Inspects input/output tensor native_type() and dispatches to the appropriate
         * typed method (apply, apply_bf16, apply_fp16, apply_q8_1).
         *
         * @param input Input tensor [rows, cols]
         * @param weight Weight tensor (gamma) [cols] - always FP32
         * @param output Output tensor [rows, cols] - must match input type
         * @param rows Number of rows
         * @param cols Number of columns
         * @param epsilon RMSNorm epsilon
         * @param mpi_ctx MPI context (optional)
         * @param device_idx Device index
         * @return true on success, false on failure or unsupported type combination
         *
         * @note This is the PRIMARY RMSNorm interface. All implementations must provide this.
         */
        virtual bool apply_tensor(
            const TensorBase *input,
            const TensorBase *weight,
            TensorBase *output,
            int rows, int cols,
            float epsilon = 1e-6f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1) = 0;

        /**
         * @brief Execute fused RMSNorm + INT8 quantization (operator fusion API)
         *
         * Fuses RMS normalization with per-row INT8 quantization in a single pass.
         * Eliminates intermediate FP32 buffer and redundant memory traffic.
         *
         * Algorithm:
         * 1. Compute RMS per row: rms = sqrt(mean(x²) + eps)
         * 2. Normalize: x_norm = x / rms
         * 3. Apply gamma: x_scaled = x_norm * gamma
         * 4. Quantize per-row: x_int8 = round(x_scaled / scale), scale = max(|x_scaled|) / 127
         *
         * Performance Benefits:
         * - Saves 1 FP32 intermediate buffer allocation (rows × cols × 4 bytes)
         * - Reduces memory bandwidth by ~33% (1 write instead of 2)
         * - Improves cache efficiency (single-pass algorithm)
         * - Expected speedup: 5-10% per RMSNorm operation
         *
         * @param input Input tensor [rows, cols] FP32
         * @param weight RMSNorm scale parameters [cols] FP32 (gamma)
         * @param output Output tensor [rows, cols] INT8
         * @param scales Per-row quantization scales [rows] FP32 (output parameter)
         * @param rows Number of rows (sequence length)
         * @param cols Hidden dimension (d_model)
         * @param epsilon RMSNorm epsilon for numerical stability (default: 1e-6)
         * @param mpi_ctx MPI context for distributed execution (nullptr = single node)
         * @param device_idx Device index for execution (-1 = host/CPU, ≥0 = GPU)
         *
         * @return true on success, false if not supported by this kernel
         *
         * @note Default implementation returns false (not implemented).
         *       FusedRMSNormQuantize kernel overrides this for optimized fused path.
         *       Standard RMSNorm kernels do not implement this (use apply() instead).
         */
        virtual bool execute(
            const float *input,
            const float *weight,
            int8_t *output,
            float *scales,
            int rows,
            int cols,
            float epsilon = 1e-6f,
            const IMPIContext *mpi_ctx = nullptr,
            int device_idx = -1)
        {
            (void)input;
            (void)weight;
            (void)output;
            (void)scales;
            (void)rows;
            (void)cols;
            (void)epsilon;
            (void)mpi_ctx;
            (void)device_idx;
            return false; // Not implemented by default (use apply() for standard RMSNorm)
        }
    };

    // =========================================================================
    // GDN (Gated Delta Network) Kernel Interfaces
    // =========================================================================

    /**
     * @brief Interface for short causal depthwise conv1d + activation
     *
     * Used by GDN layers for the QKV preprocessing convolution.
     * Implementations: CPUShortConvolution (Phase C), CUDAShortConvolution (Phase F)
     *
     * @see ShortConv1dStage for the compute stage that delegates to this interface
     */
    class ITensorShortConvolution
    {
    public:
        virtual ~ITensorShortConvolution() = default;
        /**
         * @brief Execute the explicitly bound scalar prepared-Q/K convolution.
         * @param input Original raw operands and arena activation, with no state ownership.
         * @return Enqueue success; unsupported selected implementations fail, never retry raw.
         */
        virtual bool forwardPreparedQK(const gdn::ScalarPreparedQKConvolution& input)
        { (void)input; return false; }

        /// Validate a raw CUDA/HIP stream before forwarding it to the implementation.
        void setGPUStream(void *stream)
        {
            bindGPUStream(ExplicitGPUStream{stream});
        }

        /// Bind a validated non-null GPU stream (no-op for CPU implementations).
        virtual void bindGPUStream(ExplicitGPUStream stream) { (void)stream; }

        /// Explicitly remove a borrowed GPU stream binding.
        virtual void clearGPUStreamBinding() {}

        /**
         * @brief Name the memory for the trace of each row of a body with drafts, see ServingDraftTypes.h.
         * @return False if this backend has no such kernel.
         */
        virtual bool bindDraftTrace(float *trace) { (void)trace; return false; }

        /**
         * @brief Bind cache-owned persistent GPU state before execution.
         *
         * GPU implementations must reject malformed or late bindings. CPU
         * implementations are never asked to bind device state and retain the
         * default false result.
         */
        virtual bool bindDeviceState(const GDNDeviceStateBinding &binding)
        {
            (void)binding;
            return false;
        }

        /**
         * @brief Bind a caller-owned scratch buffer for in-place prefill.
         *
         * GPU implementations use this shared workspace instead of allocating
         * one persistent scratch buffer per layer. Passing nullptr unbinds the
         * shared buffer. GPU execution fails when required scratch is absent or
         * undersized; implementations may not allocate replacement storage.
         *
         * @param scratch Device pointer to [max_seq_len * channels] floats.
         * @param scratch_size Number of float elements available in scratch.
         */
        virtual void bindScratchWorkspace(float *scratch, int scratch_size)
        {
            (void)scratch;
            (void)scratch_size;
        }

        /**
         * @brief Bind workspace for verifier-row conv-state snapshots.
         *
         * When enabled for an all-position MTP verifier graph, implementations may
         * write the conv state after each candidate verifier row into this buffer.
         * Layout is [rows, channels, kernel_size - 1] in FP32.
         */
        virtual void bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size)
        {
            (void)workspace;
            (void)rows;
            (void)state_size;
        }

        /**
         * @brief Bind workspace for speculative verifier conv state.
         *
         * Phase 13.8 verifier forwards must not mutate the live request conv
         * state before the accepted-count publication step. GPU implementations
         * use this caller-owned buffer as the mutable state for speculative
         * verifier rows after copying the live state into it on the explicit
         * graph/replay stream. Passing nullptr disables the speculative
         * workspace and must cause verifier-state capture paths to fail rather
         * than falling back to live-state mutation.
         */
        virtual void bindSpeculativeStateWorkspace(float *workspace, int state_size)
        {
            (void)workspace;
            (void)state_size;
        }

        /**
         * @brief Bind serving-row states: request r of the next request-batched
         *        call reads and advances @p states[r] in place (no request bank,
         *        no request-zero mirror). Null unbinds.
         *
         * Continuous-batching rows address persistent per-slot state, so a
         * request's state never depends on which other slots share the call.
         * @return false when the kernel cannot address external states.
         */
        virtual bool bindServingRowStates(const std::vector<float *> *states)
        {
            return states == nullptr;
        }

        /**
         * @brief Return true if this kernel can isolate live conv state per request.
         *
         * Batched MTP verifier publication is only correct when every request
         * has its own live conv-state slot.  A single shared state pointer would
         * let request N's verifier rows become request N+1's initial state.
         */
        virtual bool supportsRequestLiveStateBank(int request_count, int state_size) const
        {
            (void)request_count;
            (void)state_size;
            return false;
        }

        /**
         * @brief Restore a previously captured verifier-row conv state.
         *
         * CPU implementations copy into dst_state. GPU implementations may ignore
         * dst_state and restore their implementation-owned device state.
         */
        virtual bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream)
        {
            (void)dst_state;
            (void)row;
            (void)stream;
            return false;
        }

        /**
         * @brief Restore host-selected snapshot rows into CPU request state.
         *
         * Implementations copy each non-negative flat snapshot row into the
         * corresponding request-owned live-state slot. Request zero also
         * refreshes @p dst_state, preserving the public host-state ABI.
         */
        virtual bool restoreVerifierStateCaptureRows(
            float *dst_state,
            const int *host_row_indices,
            int request_count,
            void *stream)
        {
            (void)dst_state;
            (void)host_row_indices;
            (void)request_count;
            (void)stream;
            return false;
        }

        /**
         * @brief Restore a captured verifier-row conv state by device row index.
         *
         * GPU MTP publication uses compact device metadata to choose the
         * accepted verifier row. Implementations that support this method must
         * read @p device_row_index on @p stream and copy the corresponding
         * snapshot into implementation-owned live state without any host read.
         * @p dst_state is retained for the scalar restore ABI shape but must
         * not be refreshed by device-indexed GPU implementations; host mirror
         * adoption must be a separate explicit operation. The stream is
         * intentionally mandatory for GPU implementations.
         */
        virtual bool restoreVerifierStateCaptureRowFromDeviceIndex(
            float *dst_state,
            const int *device_row_index,
            void *stream)
        {
            (void)dst_state;
            (void)device_row_index;
            (void)stream;
            return false;
        }

        /**
         * @brief Restore request-batched conv state from device row indices.
         *
         * `device_row_indices` names one accepted verifier row per request.
         * Implementations must restore into request-owned live-state storage
         * laid out by the backend, not into one shared `gpu_state_` buffer. A
         * negative row index means no row was accepted for that request and the
         * corresponding live-state slot must remain unchanged. The optional
         * `dst_states` mirror is retained for ABI symmetry but must not be
         * refreshed by GPU hot-path implementations.
         */
        virtual bool restoreVerifierStateCaptureRowsFromDeviceIndices(
            float *dst_states,
            int dst_state_stride_floats,
            const int *device_row_indices,
            int request_count,
            int row_index_stride,
            void *stream)
        {
            (void)dst_states;
            (void)dst_state_stride_floats;
            (void)device_row_indices;
            (void)request_count;
            (void)row_index_stride;
            (void)stream;
            return false;
        }

        /**
         * @brief Publish one captured terminal conv state per padded request.
         *
         * @p device_request_seq_lens stores real rows per request, not flat
         * snapshot indices. The backend computes
         * `request * request_row_width + real_length - 1` on device and copies
         * all request states in one grouped launch.
         */
        virtual bool restoreVerifierStateCaptureRequestTerminalRows(
            float *dst_states,
            const int *device_request_seq_lens,
            int request_count,
            int request_row_width,
            void *stream)
        {
            (void)dst_states;
            (void)device_request_seq_lens;
            (void)request_count;
            (void)request_row_width;
            (void)stream;
            return false;
        }

        /// Return true when padded prefill can commit state using a dynamic real length.
        virtual bool supportsPaddedPrefillRealLength() const { return false; }

        /// Reset bound GPU state on the exact producer stream.
        virtual bool resetGPUState(void *stream)
        {
            (void)stream;
            return true;
        }

        /// Size of the immutable primary persistent conv-state bank.
        virtual size_t stateBytes() const { return 0; }

        /// Largest resident conv-state bank, if multiple live banks are held.
        virtual size_t largestStateBytes() const { return stateBytes(); }

        /// Export the immutable primary persistent state. Multi-geometry GPU
        /// callers must use exportStateForSize() so graph construction never
        /// depends on mutable selected-bank host state.
        virtual bool exportState(void *dst_host, void *dst_device, void *stream) const
        {
            (void)dst_host;
            (void)dst_device;
            (void)stream;
            return stateBytes() == 0;
        }

        virtual bool exportStateForSize(int state_size, void *dst_host, void *dst_device, void *stream)
        {
            if (state_size <= 0)
                return true;
            if (stateBytes() != static_cast<size_t>(state_size) * sizeof(float))
                return false;
            return exportState(dst_host, dst_device, stream);
        }

        /// Import the immutable primary implementation-owned state.
        /// Multi-geometry GPU callers must use importStateForSize().
        virtual bool importState(const void *src_host, const void *src_device, void *stream)
        {
            (void)src_host;
            (void)src_device;
            (void)stream;
            return stateBytes() == 0;
        }

        virtual bool importStateForSize(int state_size, const void *src_host, const void *src_device, void *stream)
        {
            if (state_size <= 0)
                return true;
            if (stateBytes() != static_cast<size_t>(state_size) * sizeof(float))
                return false;
            return importState(src_host, src_device, stream);
        }

        /**
         * @brief Apply causal depthwise conv1d + optional SiLU activation
         *
         * Handles both prefill (seq_len > 1) and decode (seq_len == 1):
         * - Prefill: full causal conv1d over sequence with zero-padding
         * - Decode: single-step update using conv_state history
         *
         * @param input     Input data [seq_len, channels]
         * @param weight    Conv weight [channels, kernel_size]
         * @param bias      Optional bias [channels] (nullptr = no bias)
         * @param output    Output [seq_len, channels]
         * @param conv_state Conv state [channels, kernel_size-1] for decode continuity
         *                   (nullptr allowed for prefill-only, required for decode)
         * @param seq_len   Sequence length (1 = decode mode)
         * @param channels  Number of channels (depthwise)
         * @param kernel_size Convolution kernel width
         * @param apply_silu Whether to apply SiLU activation after convolution
         * @return true on success
         */
        virtual bool forward(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            bool apply_silu = true) = 0;

        /**
         * @brief Apply short conv and snapshot the mutable conv state after each row.
         *
         * Snapshot rows are laid out as:
         *   state_snapshots[row * snapshot_stride_floats + state_index]
         * where state_index spans [channels, kernel_size - 1]. The caller may
         * restore one row to avoid replaying accepted verifier tokens.
         */
        virtual bool forwardWithStateSnapshots(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows,
            bool apply_silu = true)
        {
            (void)input;
            (void)weight;
            (void)bias;
            (void)output;
            (void)conv_state;
            (void)seq_len;
            (void)channels;
            (void)kernel_size;
            (void)state_snapshots;
            (void)snapshot_stride_floats;
            (void)max_snapshot_rows;
            (void)apply_silu;
            return false;
        }

        /**
         * @brief Restore conv state from a row produced by forwardWithStateSnapshots().
         */
        virtual bool restoreStateFromSnapshot(
            float *state, const float *state_snapshots,
            int snapshot_row, int snapshot_stride_floats,
            int state_floats, void *stream = nullptr)
        {
            (void)state;
            (void)state_snapshots;
            (void)snapshot_row;
            (void)snapshot_stride_floats;
            (void)state_floats;
            (void)stream;
            return false;
        }

        /**
         * @brief Prefill variant whose state commit length is read from device memory.
         *
         * GPU graph replay reads the current real length from device memory.
         * Stages upload that scalar before capture/replay on an explicit stream;
         * captured stage bodies must not record H2D nodes. CPU implementations
         * normally do not use this entry point; stages pass the effective length
         * directly to forward().
         */
        virtual bool forwardWithEffectiveSeqLen(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int channels, int kernel_size,
            const int *device_effective_seq_len,
            bool apply_silu = true)
        {
            (void)input;
            (void)weight;
            (void)bias;
            (void)output;
            (void)conv_state;
            (void)seq_len;
            (void)channels;
            (void)kernel_size;
            (void)device_effective_seq_len;
            (void)apply_silu;
            return false;
        }

        /**
         * @brief Request-batched conv forward with request-owned live state.
         *
         * `seq_len` is the flattened row count, laid out as
         * `[request_count, request_seq_len, channels]`. Implementations must
         * update request-local live-state slots for ordinary decode/prefill and
         * must use request-local speculative slots when verifier capture is
         * active. Snapshot rows remain in the existing flat verifier namespace,
         * so request `r`, row `t` writes slot `r * request_seq_len + t`.
         */
        virtual bool forwardBatchedRequests(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int request_count, int request_seq_len,
            int channels, int kernel_size,
            bool apply_silu = true)
        {
            (void)input;
            (void)weight;
            (void)bias;
            (void)output;
            (void)conv_state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)channels;
            (void)kernel_size;
            (void)apply_silu;
            return false;
        }

        /**
         * @brief Native CPU request-batched forward with host-owned real lengths.
         *
         * CPU serving already owns immutable request lengths in ordinary host
         * memory.  A conforming implementation must process the flattened
         * request matrix as grouped work, preserve one live state slot per
         * request, and zero padded rows.  Calling `forward()` once per request
         * is not a grouped implementation.
         * @param request_seq_len Physical rows of each request. 0: the live rows
         *        of the requests follow each other, `seq_len` in all, without padding.
         */
        virtual bool forwardBatchedRequestsWithHostSeqLens(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int request_count, int request_seq_len,
            int channels, int kernel_size,
            const int *host_request_seq_lens,
            bool apply_silu = true)
        {
            (void)input;
            (void)weight;
            (void)bias;
            (void)output;
            (void)conv_state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)channels;
            (void)kernel_size;
            (void)host_request_seq_lens;
            (void)apply_silu;
            return false;
        }

        /**
         * @brief Native request-batched forward with device-owned real lengths.
         *
         * This is the production variable-length GPU entry point. The backend
         * must launch the request matrix as grouped work, read one real length
         * per request from @p device_request_seq_lens, zero padded output rows,
         * and commit each request's live state at its own terminal real row.
         * Implementations must not copy lengths to the host or replay requests
         * through the scalar `forward()` API.
         */
        virtual bool forwardBatchedRequestsWithDeviceSeqLens(
            const float *input, const float *weight, const float *bias,
            float *output, float *conv_state,
            int seq_len, int request_count, int request_seq_len,
            int channels, int kernel_size,
            const int *device_request_seq_lens,
            bool apply_silu = true)
        {
            (void)input;
            (void)weight;
            (void)bias;
            (void)output;
            (void)conv_state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)channels;
            (void)kernel_size;
            (void)device_request_seq_lens;
            (void)apply_silu;
            return false;
        }
    };

    /**
     * @brief Interface for Gated Delta Net recurrence kernel
     *
     * Implements the delta rule linear attention recurrence:
     *   S_t = exp(g_t) * S_{t-1}
     *   kv = S_t * k_t
     *   delta = (v_t - kv) * beta_t
     *   S_t += outer(k_t, delta)
     *   o_t = S_t * q_t
     *
     * Inputs are pre-processed: Q/K are already L2-normalized and scaled,
     * gate/beta are already computed (exp-decay gate, sigmoid-beta).
     *
     * Implementations: CPUGatedDeltaNet (Phase C), CUDAGatedDeltaNet (Phase F)
     *
     * @see GDNRecurrenceStage for the compute stage that delegates to this interface
     */
    class ITensorGatedDeltaNet
    {
    public:
        virtual ~ITensorGatedDeltaNet() = default;

        /** @return Immutable physical orientation of every owned recurrence bank. */
        virtual GDNRecurrenceStateLayout recurrenceStateLayout() const noexcept
        {
            return GDNRecurrenceStateLayout::KeyMajorValueContiguous;
        }

        /**
         * @brief Bind row snapshots only in the live owner's physical orientation.
         * @param workspace Borrowed arena storage, retained through graph retirement.
         * @param rows Admitted snapshot row count; zero clears the binding.
         * @param state_size FP32 elements per snapshot, not allocation capacity.
         * @param layout Immutable format sealed by the graph's state owner.
         * @throws std::invalid_argument Before changing a binding on a format mismatch.
         */
        void bindRecurrenceStateCaptureWorkspace(float *workspace,
                                                 int rows,
                                                 int state_size,
                                                 GDNRecurrenceStateLayout layout)
        {
            if (!validGDNRecurrenceStateLayout(layout) || layout != recurrenceStateLayout())
                throw std::invalid_argument(
                    "GDN snapshot layout differs from its live state owner");
            bindVerifierStateCaptureWorkspace(workspace, rows, state_size);
        }

        /**
         * @brief Bind a borrowed speculative bank in the immutable live-bank format.
         * @param workspace Arena-owned storage, or null to clear the binding.
         * @param state_size Admitted FP32 element extent.
         * @param layout Physical format authenticated by the state owner.
         * @throws std::invalid_argument Before changing a binding on a format mismatch.
         */
        void bindRecurrenceSpeculativeWorkspace(float *workspace,
                                                int state_size,
                                                GDNRecurrenceStateLayout layout)
        {
            if (!validGDNRecurrenceStateLayout(layout) || layout != recurrenceStateLayout())
                throw std::invalid_argument(
                    "GDN speculative layout differs from its live state owner");
            bindSpeculativeStateWorkspace(workspace, state_size);
        }

        /// Validate a raw CUDA/HIP stream before forwarding it to the implementation.
        void setGPUStream(void *stream)
        {
            bindGPUStream(ExplicitGPUStream{stream});
        }

        /// Bind a validated non-null GPU stream (no-op for CPU implementations).
        virtual void bindGPUStream(ExplicitGPUStream stream) { (void)stream; }

        /// Explicitly remove a borrowed GPU stream binding.
        virtual void clearGPUStreamBinding() {}

        /**
         * @brief Name the memory for the trace of each row of a body with drafts, see ServingDraftTypes.h.
         * @return False if this backend has no such kernel.
         */
        virtual bool bindDraftTrace(float *trace) { (void)trace; return false; }

        /**
         * @brief Bind cache-owned persistent GPU state before execution.
         */
        virtual bool bindDeviceState(const GDNDeviceStateBinding &binding)
        {
            (void)binding;
            return false;
        }

        /**
         * @brief Freeze a GPU retained transaction over caller-leased workspace and canonical state.
         * @param sources Immutable raw merged inputs; no legacy state or snapshot bindings.
         * @param binding Exact geometry, workspace views, stable manager identity and capture stream.
         * @return Immutable invocation borrowing this kernel and caller-owned storage/source lifetimes.
         * @throws std::logic_error On a backend without this explicit implementation.
         * @details Preparation is cold; it never provisions live state or changes shared stream bindings.
         */
        virtual std::unique_ptr<gdn::IGDNPreparedRetainedInvocation> prepareRetainedInvocation(
            const gdn::MergedRecurrenceInput &sources,
            const gdn::GDNRetainedInvocationBinding &binding) const
        {
            (void)sources;
            (void)binding;
            throw std::logic_error("This backend has no prepared GPU retained GDN implementation");
        }

        /// Reset bound GPU state on the exact producer stream.
        virtual bool resetGPUState(void *stream)
        {
            (void)stream;
            return true;
        }

        /// Size of the immutable primary persistent recurrence-state bank.
        virtual size_t stateBytes() const { return 0; }

        /// Largest resident recurrence-state bank, if multiple live banks are held.
        virtual size_t largestStateBytes() const { return stateBytes(); }

        /// Export the immutable primary persistent state. Multi-geometry GPU
        /// callers must use exportStateForSize() so graph construction never
        /// depends on mutable selected-bank host state.
        virtual bool exportState(void *dst_host, void *dst_device, void *stream) const
        {
            (void)dst_host;
            (void)dst_device;
            (void)stream;
            return stateBytes() == 0;
        }

        virtual bool exportStateForSize(int state_size, void *dst_host, void *dst_device, void *stream)
        {
            if (state_size <= 0)
                return true;
            if (stateBytes() != static_cast<size_t>(state_size) * sizeof(float))
                return false;
            return exportState(dst_host, dst_device, stream);
        }

        /// Import the immutable primary implementation-owned state.
        /// Multi-geometry GPU callers must use importStateForSize().
        virtual bool importState(const void *src_host, const void *src_device, void *stream)
        {
            (void)src_host;
            (void)src_device;
            (void)stream;
            return stateBytes() == 0;
        }

        virtual bool importStateForSize(int state_size, const void *src_host, const void *src_device, void *stream)
        {
            if (state_size <= 0)
                return true;
            if (stateBytes() != static_cast<size_t>(state_size) * sizeof(float))
                return false;
            return importState(src_host, src_device, stream);
        }

        /// Check if GPU state is allocated with the required size.
        /// Used by graph capture preflight to verify warmup has occurred.
        virtual bool isGPUStateReady(int required_state_size) const
        {
            (void)required_state_size;
            return false;
        }

        /// Return true when padded prefill can commit recurrence state using a dynamic real length.
        virtual bool supportsPaddedPrefillRealLength() const { return false; }

        /**
         * @brief Bind workspace for verifier-row recurrence-state snapshots.
         *
         * When enabled for an all-position MTP verifier graph, implementations may
         * write the recurrence state after each candidate verifier row into this
         * buffer. Each row contains a complete backend state: CPUGDNStateLayout
         * on CPU and [heads, native head matrix] FP32 storage on GPU. The
         * immutable device owner names the matrix's inner axes.
         */
        /**
         * @brief Publish accepted request prefixes from an explicitly owned transaction.
         * @param transaction Stage-owned immutable slots and checked logical geometry.
         * @param destination Public canonical request-zero state.
         * @param rows Accepted flattened row for each request, or negative for rejection.
         * @return Whether every candidate was validated and atomically published.
         */
        virtual bool restoreCPUSharedStateRows(const CPUSharedGDNTransaction &transaction,
            float *destination,const int *rows) {
            (void)transaction; (void)destination; (void)rows;
            throw std::invalid_argument("Backend does not implement explicit CPU shared GDN publication");
        }
        /**
         * @brief Bind arena-backed CPU epoch checkpoints and raw log.
         * @param slots Persistent immutable candidate payload, or null to retire it.
         * @param slot_floats Admitted FP32 capacity of the candidate payload.
         * @param rows Admitted flattened candidate-row capacity.
         * @throws std::invalid_argument if a backend receives a nonempty binding
         *         without implementing shared CPU epoch snapshots.
         */
        virtual void bindCPUSharedStateCapture(float *slots,size_t slot_floats,int rows) {
            if (slots || slot_floats || rows)
                throw std::invalid_argument("Backend does not implement CPU shared epoch snapshot binding");
        }

        virtual void bindVerifierStateCaptureWorkspace(float *workspace, int rows, int state_size)
        {
            (void)workspace;
            (void)rows;
            (void)state_size;
        }

        /**
         * @brief Bind workspace for speculative verifier recurrence state.
         *
         * Stateful GPU verifier forwards use this caller-owned buffer as the
         * mutable recurrence state while writing verifier state slots.
         */
        virtual void bindSpeculativeStateWorkspace(float *workspace, int state_size)
        {
            (void)workspace;
            (void)state_size;
        }

        /**
         * @brief Bind serving-row states: request r of the next request-batched
         *        call reads and advances @p states[r] in place (no request bank,
         *        no request-zero mirror). Null unbinds.
         *
         * Continuous-batching rows address persistent per-slot state, so a
         * request's state never depends on which other slots share the call.
         * @return false when the kernel cannot address external states.
         */
        virtual bool bindServingRowStates(const std::vector<float *> *states)
        {
            return states == nullptr;
        }

        /**
         * @brief Return true if this kernel can isolate recurrence state per request.
         *
         * Request-batched verifier rows need one live recurrence state slot per
         * request. This capability deliberately excludes scalar loops over a
         * single shared state pointer.
         */
        virtual bool supportsRequestLiveStateBank(int request_count, int state_size) const
        {
            (void)request_count;
            (void)state_size;
            return false;
        }

        /**
         * @brief Restore a previously captured verifier-row recurrence state.
         *
         * CPU implementations copy into dst_state. GPU implementations may ignore
         * dst_state and restore their implementation-owned device state.
         */
        virtual bool restoreVerifierStateCaptureRow(float *dst_state, int row, void *stream)
        {
            (void)dst_state;
            (void)row;
            (void)stream;
            return false;
        }

        /**
         * @brief Restore host-selected recurrence snapshots by request.
         *
         * This is the CPU counterpart of device-indexed grouped publication;
         * it updates request-owned live-state slots directly and never replays
         * a scalar recurrence row.
         */
        virtual bool restoreVerifierStateCaptureRows(
            float *dst_state,
            const int *host_row_indices,
            int request_count,
            void *stream)
        {
            (void)dst_state;
            (void)host_row_indices;
            (void)request_count;
            (void)stream;
            return false;
        }

        /**
         * @brief Restore a captured verifier-row recurrence state by device row index.
         *
         * This is the device-resident companion to restoreVerifierStateCaptureRow().
         * It exists so MTP accepted-state publication can consume compact GPU
         * verifier metadata directly instead of synchronizing a row index to
         * the host. GPU implementations must use @p stream, must not launch
         * on an implicit/default stream, and must not refresh @p dst_state from
         * device memory. Host mirror adoption belongs in a separate explicit
         * non-hot-path operation.
         */
        virtual bool restoreVerifierStateCaptureRowFromDeviceIndex(
            float *dst_state,
            const int *device_row_index,
            void *stream)
        {
            (void)dst_state;
            (void)device_row_index;
            (void)stream;
            return false;
        }

        /**
         * @brief Restore request-batched recurrence state from device row indices.
         *
         * This is the tensor-kernel companion to
         * IComputeStage::restoreVerifierStateCaptureRowsFromDeviceIndices().
         * GPU implementations must consume @p device_row_indices on @p stream
         * and write each request into independent live-state storage. A
         * negative row index means that request stays at its pre-verifier
         * state. Returning false is the correct behavior until both the capture
         * layout and the live-state bank are request-aware.
         */
        virtual bool restoreVerifierStateCaptureRowsFromDeviceIndices(
            float *dst_states,
            int dst_state_stride_floats,
            const int *device_row_indices,
            int request_count,
            int row_index_stride,
            void *stream)
        {
            (void)dst_states;
            (void)dst_state_stride_floats;
            (void)device_row_indices;
            (void)request_count;
            (void)row_index_stride;
            (void)stream;
            return false;
        }

        /**
         * @brief Publish one captured terminal recurrence state per request.
         *
         * Real request lengths remain device-resident. The backend derives flat
         * terminal snapshot rows and copies the complete request state bank in
         * one launch, without host-visible row indices.
         */
        virtual bool restoreVerifierStateCaptureRequestTerminalRows(
            float *dst_states,
            const int *device_request_seq_lens,
            int request_count,
            int request_row_width,
            void *stream)
        {
            (void)dst_states;
            (void)device_request_seq_lens;
            (void)request_count;
            (void)request_row_width;
            (void)stream;
            return false;
        }

        /**
         * @brief Transform merged QKV rows in caller-owned device workspace.
         *
         * Splits a merged [seq_len, q_dim + k_dim + v_dim] device buffer into
         * separate contiguous Q, K, V device arrays. Handles Qwen GDN modular
         * Q/K tiling:
         *   k_head_for_v_head_j = (j + global_v_head_offset) % n_k_heads
         *
         * This operation is invoked only for GPU paths that require separate
         * contiguous matrices for a downstream recurrence variant. Scratch is
         * bound by the graph workspace before capture; implementations must
         * never allocate private storage from this method. A false result is a
         * fatal execution error, not permission for a host or allocation-based
         * alternate path.
         *
         * @param d_merged_qkv  Device pointer to merged QKV buffer
         * @param d_q           [out] Device pointer to deinterleaved Q [seq_len, n_v_heads * d_k]
         * @param d_k           [out] Device pointer to deinterleaved K [seq_len, n_v_heads * d_k]
         * @param d_v           [out] Device pointer to deinterleaved V [seq_len, n_v_heads * d_v]
         * @param rows          Physical request strides and borrowed live lengths;
         *                      inactive rows are neither read nor written.
         * @param n_k_heads     Key head count in merged buffer
         * @param n_v_heads     Value head count (output head count)
         * @param d_k           Key/query head dimension
         * @param d_v           Value head dimension
         * @param global_v_head_offset  TP modular repeat offset
         * @return true after successful enqueue on the exact bound stream.
         */
        virtual bool deinterleave_qkv_device(
            const float *d_merged_qkv,
            float *&d_q, float *&d_k, float *&d_v,
            DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
            int head_dim_k, int head_dim_v, int global_v_head_offset)
        {
            (void)d_merged_qkv;
            (void)d_q;
            (void)d_k;
            (void)d_v;
            (void)rows;
            (void)n_k_heads;
            (void)n_v_heads;
            (void)head_dim_k;
            (void)head_dim_v;
            (void)global_v_head_offset;
            return false;
        }

        /**
         * @brief Query whether this backend provides fused deinterleave+prenorm+recurrence prefill.
         */
        virtual bool supportsPreNormMergedPrefill(
            int requests, int per_request, int heads, int d_k, int d_v, bool use_qk_l2norm) const noexcept
        {
            (void)requests; (void)per_request; (void)heads; (void)d_k; (void)d_v; (void)use_qk_l2norm;
            return false;
        }

        /**
         * @brief Execute fused merged-QKV deinterleave + Q/K L2-norm + long-prefill recurrence.
         */
        virtual bool forwardPreNormMergedPrefill(
            const float *d_merged_qkv,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output,
            DeviceRequestRowRanges rows, int n_k_heads, int n_v_heads,
            int d_k, int d_v, int global_v_head_offset)
        {
            (void)d_merged_qkv; (void)alpha; (void)beta_raw; (void)A_log; (void)dt_bias;
            (void)output; (void)rows; (void)n_k_heads; (void)n_v_heads;
            (void)d_k; (void)d_v; (void)global_v_head_offset;
            return false;
        }

        /**
         * @brief Bind caller-owned scratch for merged-QKV deinterleaving.
         *
         * GPU implementations use this workspace instead of keeping private
         * deinterleave storage per GDN layer. Passing nullptr explicitly
         * unbinds the buffer; any later operation that requires it must fail.
         *
         * @param scratch Device pointer to the deinterleave scratch buffer.
         * @param scratch_size Number of float elements available in scratch.
         */
        virtual void bindDeinterleaveWorkspace(float *scratch, size_t scratch_size)
        {
            (void)scratch;
            (void)scratch_size;
        }

        /**
         * @brief Chunk-parallel prefill: process full sequence
         *
         * The kernel is responsible for ALL math: L2 normalization,
         * query scaling, gate computation, and recurrence.
         *
         * @param Q         Raw query [seq_len, n_heads * d_k]
         * @param K         Raw key [seq_len, n_heads * d_k]
         * @param V         Value [seq_len, n_heads * d_v]
         * @param alpha     A projection [seq_len, n_heads]
         * @param beta_raw  B projection [seq_len, n_heads]
         * @param A_log     Learnable log-space gate [n_heads]
         * @param dt_bias   Learnable dt bias [n_heads]
         * @param output    Output context [seq_len, n_heads * d_v]
         * @param state     Backend-owned state: CPU CPUGDNStateLayout checkpoint/history;
         *                  GPU dense [n_heads,d_k,d_v]. Updated without partial-epoch flushes.
         * @param seq_len   Sequence length
         * @param n_heads   Number of attention heads
         * @param d_k       Key head dimension
         * @param d_v       Value head dimension
         * @param chunk_size Chunk size for chunked processing (0 = sequential)
         * @param use_qk_l2norm Apply L2 normalization to Q and K
         * @return true on success
         */
        virtual bool chunk_forward(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm) = 0;

        /**
         * @brief Consume a sealed scalar prepared-Q/K producer on the original state owner.
         * @param input Original merged V/gates and explicit compact prepared activation.
         * @return Enqueue success; failure never selects a different input program.
         */
        virtual bool chunkForwardPreparedQK(const gdn::ScalarPreparedQKRecurrence& input)
        { (void)input; return false; }

        /**
         * @brief Execute ordinary decode or prefill directly from merged QKV rows.
         *
         * The source layout is one row per token:
         *
         *   [Q(n_k_heads*d_k) | K(n_k_heads*d_k) | V(n_heads*d_v)]
         *
         * For local value head @p h, Q and K are selected from
         * `(h + global_v_head_offset) mod n_k_heads`; V remains indexed by the
         * local head. Implementations own any backend-specific layout handling.
         * CPU kernels consume the row strides directly, while GPU kernels may
         * launch their graph-captured device transform before recurrence. The
         * caller must never materialize a host-side Q/K/V copy as an alternate
         * path.
         * Merged source and output byte ranges must be disjoint, including partial
         * views. GPU direct-input entrypoints reject overlap before enqueue. The
         * existing live-state owner may update its own bank in place; that state
         * alias is independent of the source/output contract.
         *
         * This operation is mandatory for every backend. It covers ordinary
         * live-state execution; verifier snapshots, request-batched state banks,
         * and graph-replay effective-length scalars retain their explicit APIs.
         *
         * @param merged_qkv First merged source row.
         * @param qkv_stride Source-row stride in FP32 elements.
         * @param alpha Per-row/per-local-head gate projection.
         * @param beta_raw Per-row/per-local-head raw beta projection.
         * @param A_log Per-local-head learned gate scale.
         * @param dt_bias Per-local-head learned time-step bias.
         * @param output Contiguous `[seq_len, n_heads*d_v]` output.
         * @param state Live recurrence state, updated in place on CPU. GPU
         *        implementations resolve their bound persistent state owner.
         * @param seq_len Number of real rows to advance.
         * @param n_k_heads Number of Q/K heads encoded in each source row.
         * @param n_heads Number of participant-local V/output heads.
         * @param d_k Q/K width and recurrence-state row count.
         * @param d_v V/output width.
         * @param global_v_head_offset Global first V-head index for modular Q/K
         *        selection under tensor parallelism.
         * @param chunk_size Backend scheduling hint; arithmetic remains fixed.
         * @param use_qk_l2norm Whether to normalize Q/K before recurrence.
         * @return true after exact recurrence completion; false is a fatal
         *         execution error, never a request to use another path.
         */
        virtual bool chunkForwardMergedQKV(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, int chunk_size,
            bool use_qk_l2norm) = 0;

        /**
         * @brief Chunk prefill with recurrence-state snapshots after each row.
         *
         * Snapshot rows are laid out as:
         *   state_snapshots[row * snapshot_stride_floats + state_index]
         * where state_index spans the complete backend state extent. CPU snapshots
         * include phase and raw history from CPUGDNStateLayout; GPU snapshots
         * contain dense [n_heads,d_k,d_v] matrices.
         * CPU implementations publish the terminal snapshot back to @p state.
         * A backend may materialize snapshots directly during recurrence, but it
         * must preserve serial-row arithmetic and may not replay rows afterward.
         */
        virtual bool chunkForwardWithStateSnapshots(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows)
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)chunk_size;
            (void)use_qk_l2norm;
            (void)state_snapshots;
            (void)snapshot_stride_floats;
            (void)max_snapshot_rows;
            return false;
        }

        /**
         * @brief Advance n requests by the same few tokens each, in the bank of all seats, on a GPU.
         *
         * The seats are device data: SeatStateScope of the caller names them. All rows are live, so there are no
         * lengths. The arithmetic of a row does not depend on n.
         * @return False if this backend has no such kernel or the operands are incomplete; the caller fails.
         */
        virtual bool recurrentStepOfSeats(
            const float *merged_qkv, const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias, float *output,
            int requests, int rows_per_request, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, bool use_qk_l2norm)
        {
            (void)merged_qkv; (void)alpha; (void)beta_raw; (void)A_log; (void)dt_bias; (void)output;
            (void)requests; (void)rows_per_request; (void)n_k_heads; (void)n_heads; (void)d_k; (void)d_v; (void)global_v_head_offset; (void)use_qk_l2norm;
            return false;
        }

        /**
         * @brief Decode-equivalent verifier chunk directly from a merged QKV row layout.
         *
         * Some graph builders store GDN Q/K/V as one tensor row:
         *
         *   [Q(n_k_heads*d_k) | K(n_k_heads*d_k) | V(n_heads*d_v)]
         *
         * All-position MTP verifier chunks are latency-sensitive, so backends
         * serving a merged verifier graph consume this layout directly and
         * publish the same post-row snapshots as serial recurrent_step(). The
         * supplied live @p state remains unchanged until the accepted snapshot
         * is explicitly published by the transaction owner.
         *
         * The Q/K head for local V-head h is:
         *
         *   qk_head = (h + global_v_head_offset) mod n_k_heads
         *
         * Returning false is a fatal contract violation for a graph that chose
         * this layout; callers must not reconstruct rows through another path.
         */
        virtual bool chunkForwardMergedQKVWithStateSnapshots(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, int chunk_size, bool use_qk_l2norm,
            float *state_snapshots, int snapshot_stride_floats,
            int max_snapshot_rows)
        {
            (void)merged_qkv;
            (void)qkv_stride;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)n_k_heads;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)global_v_head_offset;
            (void)chunk_size;
            (void)use_qk_l2norm;
            (void)state_snapshots;
            (void)snapshot_stride_floats;
            (void)max_snapshot_rows;
            return false;
        }

        /**
         * @brief Restore recurrence state from a row produced by chunkForwardWithStateSnapshots().
         */
        virtual bool restoreStateFromSnapshot(
            float *state, const float *state_snapshots,
            int snapshot_row, int snapshot_stride_floats,
            int state_floats, void *stream = nullptr)
        {
            (void)state;
            (void)state_snapshots;
            (void)snapshot_row;
            (void)snapshot_stride_floats;
            (void)state_floats;
            (void)stream;
            return false;
        }

        /**
         * @brief Chunk prefill variant with a graph-replay-updated real length.
         *
         * The launch shape remains tied to seq_len (the bucket size), while the
         * kernel reads device_effective_seq_len to decide how many leading rows
         * advance recurrent state. Padded output rows are inert and must not
         * affect subsequent decode state.
         */
        virtual bool chunkForwardWithEffectiveSeqLen(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            const int *device_effective_seq_len)
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)chunk_size;
            (void)use_qk_l2norm;
            (void)device_effective_seq_len;
            return false;
        }

        /**
         * @brief Request-batched GDN recurrence with request-owned live state.
         *
         * `seq_len` is flattened as `[request_count, request_seq_len]`.
         * Implementations must process each request against its own live or
         * speculative recurrence-state slot and write snapshots into the flat
         * verifier-row namespace (`request * request_seq_len + row`).
         */
        virtual bool chunkForwardBatchedRequests(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm)
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)chunk_size;
            (void)use_qk_l2norm;
            return false;
        }

        /**
         * @brief Native CPU request-batched recurrence with host real lengths.
         *
         * The backend must own one recurrence state per request and schedule
         * independent `(request, head)` work in one grouped region while each
         * head preserves serial timestep order.  Padded rows are inert and
         * produce zero output.
         * @param request_seq_len Physical rows of each request, or 0 if their live rows follow each other.
         */
        virtual bool chunkForwardBatchedRequestsWithHostSeqLens(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            const int *host_request_seq_lens)
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)chunk_size;
            (void)use_qk_l2norm;
            (void)host_request_seq_lens;
            return false;
        }

        /**
         * @brief Grouped CPU recurrence directly over merged Q/K/V rows.
         *
         * Qwen GDN stores each row as
         * `[Q(n_k_heads*d_k), K(n_k_heads*d_k), V(n_heads*d_v)]`.
         * This contract combines request isolation with the modular Q/K head
         * mapping so production CPU batching does not first materialize three
         * temporary tensors.
         * @param request_seq_len Physical rows of each request, or 0 if their live rows follow each other.
         */
        virtual bool chunkForwardBatchedMergedQKVWithHostSeqLens(
            const float *merged_qkv, int qkv_stride,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_k_heads, int n_heads, int d_k, int d_v,
            int global_v_head_offset, bool use_qk_l2norm,
            const int *host_request_seq_lens)
        {
            (void)merged_qkv;
            (void)qkv_stride;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)n_k_heads;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)global_v_head_offset;
            (void)use_qk_l2norm;
            (void)host_request_seq_lens;
            return false;
        }

        /**
         * @brief Native request-batched recurrence with device-owned real lengths.
         *
         * The grouped backend reads @p device_request_seq_lens directly, keeps
         * every request on its own recurrent-state slot, emits zeroes for padded
         * rows, and commits state after the last real row. A host request loop or
         * scalar-row replay is not a conforming production implementation.
         */
        virtual bool chunkForwardBatchedRequestsWithDeviceSeqLens(
            const float *Q, const float *K, const float *V,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int seq_len, int request_count, int request_seq_len,
            int n_heads, int d_k, int d_v,
            int chunk_size, bool use_qk_l2norm,
            const int *device_request_seq_lens)
        {
            (void)Q;
            (void)K;
            (void)V;
            (void)alpha;
            (void)beta_raw;
            (void)A_log;
            (void)dt_bias;
            (void)output;
            (void)state;
            (void)seq_len;
            (void)request_count;
            (void)request_seq_len;
            (void)n_heads;
            (void)d_k;
            (void)d_v;
            (void)chunk_size;
            (void)use_qk_l2norm;
            (void)device_request_seq_lens;
            return false;
        }

        /**
         * @brief Single-step decode recurrence
         *
         * The kernel is responsible for ALL math: L2 normalization,
         * query scaling, gate computation, and recurrence.
         *
         * @param q         Raw query [n_heads * d_k]
         * @param k         Raw key [n_heads * d_k]
         * @param v         Value [n_heads * d_v]
         * @param alpha     A projection [n_heads]
         * @param beta_raw  B projection [n_heads]
         * @param A_log     Learnable log-space gate [n_heads]
         * @param dt_bias   Learnable dt bias [n_heads]
         * @param output    Output context [n_heads * d_v]
         * @param state     Backend-owned state: CPU CPUGDNStateLayout checkpoint/history;
         *                  GPU dense [n_heads,d_k,d_v]. Updated without partial-epoch flushes.
         * @param n_heads   Number of attention heads
         * @param d_k       Key head dimension
         * @param d_v       Value head dimension
         * @param use_qk_l2norm Apply L2 normalization to Q and K
         * @return true on success
         */
        virtual bool recurrent_step(
            const float *q, const float *k, const float *v,
            const float *alpha, const float *beta_raw,
            const float *A_log, const float *dt_bias,
            float *output, float *state,
            int n_heads, int d_k, int d_v,
            bool use_qk_l2norm) = 0;
    };

} // namespace llaminar2
