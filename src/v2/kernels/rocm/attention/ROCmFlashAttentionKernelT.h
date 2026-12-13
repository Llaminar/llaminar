/**
 * @file ROCmFlashAttentionKernelT.h
 * @brief ROCm/HIP Flash Attention kernel implementing ITensorAttention
 *
 * Implements Flash Attention 2 for prefill (seq_len > 1) and
 * Flash Decoding for decode (seq_len = 1).
 *
 * Target Architecture: AMD MI50 (gfx906 / Vega 20)
 *
 * MI50 Architecture Characteristics:
 *   - 64 Compute Units (CUs), 64 wavefronts max per CU
 *   - Wavefront size: 64 threads (vs CUDA's 32)
 *   - 64KB LDS per CU (shared memory equivalent)
 *   - 16GB HBM2 @ 1024 GB/s bandwidth
 *   - No Matrix Cores (added in CDNA1/MI100) - use VALU for GEMM
 *   - FP32 peak: 13.4 TFLOPS, FP16 peak: 26.8 TFLOPS (packed math)
 *   - Supports FP16/BF16 packed math via v_pk_* instructions
 *
 * Algorithm selection is automatic based on seq_len:
 * - seq_len > 1: Flash Attention 2 (tile over Q and K/V with online softmax)
 * - seq_len = 1: Flash Decoding (split-K parallelism over KV cache)
 *
 * Key Differences from CUDA Implementation:
 *   1. No WMMA/Tensor Cores - use vectorized VALU for GEMM
 *   2. Wavefront size 64 vs warp size 32 - adjust reduction patterns
 *   3. LDS (Local Data Share) vs shared memory - same concept, different API
 *   4. No cp.async - use explicit async copy via buffer_load_* intrinsics
 *   5. Different occupancy model - balance LDS/VGPR usage per CU
 *
 * @author David Sanftenberg
 */

#pragma once

#include "../../../backends/IWorkerGPUContext.h"
#include "../../../execution/config/RuntimeConfig.h"
#include "../../../interfaces/IWorkspaceConsumer.h"
#include "../../attention/AttentionWorkspaceContract.h"
#include "../../../tensors/TensorKernels.h"
#include "../../../tensors/Tensors.h"
#include "../../../utils/MPIContext.h"
#include "../../attention/AttentionDeviceParams.h"
#include <cstdint>

namespace llaminar2
{
    // Forward declarations for IWorkspaceConsumer
    class DeviceWorkspaceManager;
    struct WorkspaceRequirements;

    namespace rocm
    {
        namespace fa2_policy
        {
            struct ROCmFA2PhysicalDeviceProperties;
        }

        /**
         * @brief Query immutable ROCm properties used by FA2 graph planning.
         *
         * This backend boundary deliberately returns a runtime-neutral policy
         * type. Callers that also compile CUDA support therefore never need to
         * include HIP headers in the same translation unit as CUDA headers.
         * Invalid device ordinals and failed property queries are fatal because
         * capture must never guess a launch geometry.
         *
         * @param device_idx Participant-local HIP device ordinal.
         * @return Valid compute-unit and per-workgroup LDS capacities.
         * @throws std::runtime_error when HIP cannot provide exact properties.
         */
        [[nodiscard]] fa2_policy::ROCmFA2PhysicalDeviceProperties
        queryROCmFlashAttentionDeviceProperties(int device_idx);

        // =============================================================================
        // Attention Workspace Buffer Names
        // =============================================================================

        /**
         * Standard buffer names for Flash Attention workspace.
         * Flash Decoding requires partial output buffers for split-K reduction.
         */
        namespace AttentionWorkspaceBuffers
        {
            /// Partial attention output [batch × n_heads × num_splits × head_dim] FP32
            constexpr const char *PARTIAL_OUTPUT =
                attention_workspace::kPartialOutput;
            /// Max scores per split [batch × n_heads × num_splits] FP32
            constexpr const char *PARTIAL_M = attention_workspace::kPartialM;
            /// Logsumexp per split [batch × n_heads × num_splits] FP32
            constexpr const char *PARTIAL_L = attention_workspace::kPartialL;
            /// Device-resident dynamic params (kv_len, position_offset, mask_stride)
            constexpr const char *DEVICE_PARAMS =
                attention_workspace::kDeviceParams;
            /// Temporary FP32 K buffer for mixed-precision KV conversion
            constexpr const char *K_TMP_FP32 =
                attention_workspace::kKeyTemporaryFP32;
            /// Temporary FP32 V buffer for mixed-precision KV conversion
            constexpr const char *V_TMP_FP32 =
                attention_workspace::kValueTemporaryFP32;
            /// Self-resetting per-(batch,head) split-completion counters for single-launch FlashDecode LBR
            constexpr const char *SPLIT_DONE_COUNTERS = "attn_split_done_counters";
        }

        // Forward declaration of precision element type mapping
        namespace detail
        {
            template <ActivationPrecision P>
            struct PrecisionElement;

            template <>
            struct PrecisionElement<ActivationPrecision::FP32>
            {
                using Type = float;
            };

            template <>
            struct PrecisionElement<ActivationPrecision::FP16>
            {
                using Type = uint16_t; // __half via HIP
            };

            template <>
            struct PrecisionElement<ActivationPrecision::BF16>
            {
                using Type = uint16_t; // hip_bfloat16
            };
        } // namespace detail

        /**
         * @brief ROCm Flash Attention kernel template
         *
         * @tparam Precision Activation precision (FP32, FP16, BF16)
         *
         * Implements ITensorAttention interface for AMD GPU execution.
         * Automatically selects between Flash Attention 2 (prefill) and
         * Flash Decoding (decode) based on sequence length.
         *
         * MI50-Specific Optimizations:
         *   - Vectorized FP16 packed math (v_pk_fma_f16) for 2x throughput
         *   - Explicit wavefront-wide reductions using DPP (Data Parallel Primitives)
         *   - LDS bank conflict avoidance with padding
         *   - Occupancy tuning for 64KB LDS per CU
         */
        template <ActivationPrecision Precision>
        class ROCmFlashAttentionKernelT : public ITensorAttention
        {
        public:
            using ElementType = typename detail::PrecisionElement<Precision>::Type;

            /**
             * @brief Construct a ROCm Flash Attention kernel
             * @param device_idx ROCm device index (0-based)
             */
            explicit ROCmFlashAttentionKernelT(int device_idx = -1);
            ~ROCmFlashAttentionKernelT() override;

            // Non-copyable, moveable
            ROCmFlashAttentionKernelT(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT &operator=(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT(ROCmFlashAttentionKernelT &&) noexcept;
            ROCmFlashAttentionKernelT &operator=(ROCmFlashAttentionKernelT &&) noexcept;

            /**
             * @brief Check if kernel supports a specific device
             * @param device_idx Device index (-1 = CPU, >=0 = GPU)
             * @return true if device_idx >= 0 (GPU only)
             */
            bool supports_device(int device_idx) const override
            {
                return device_idx >= 0; // GPU only
            }

            void bindGPUStream(ExplicitGPUStream stream) override { stream_ = stream.get(); }
            void clearGPUStreamBinding() override { stream_ = nullptr; }

            /**
             * @brief Compute single-sequence attention
             *
             * Dispatches to Flash Attention 2 (seq_len > 1) or Flash Decoding (seq_len = 1).
             *
             * @param Q Query tensor [seq_len, n_heads, head_dim]
             * @param K Key tensor [kv_len, n_kv_heads, head_dim]
             * @param V Value tensor [kv_len, n_kv_heads, head_dim]
             * @param output Output tensor [seq_len, n_heads, head_dim]
             * @param seq_len Query sequence length
             * @param n_heads Number of query heads
             * @param n_kv_heads Number of key/value heads (GQA: n_heads % n_kv_heads == 0)
             * @param head_dim Dimension per head
             * @param causal Apply causal (lower-triangular) masking
             * @param window_size Sliding window size (-1 = disabled)
             * @param workspace_scores Unused (Flash Attention doesn't need score workspace)
             * @param workspace_buffer Unused
             * @param workspace_context Unused
             * @param workspace_mask Pre-built attention mask (optional)
             * @param use_bf16 Ignored (use template parameter)
             * @param mpi_ctx MPI context (unused for now)
             * @param device_idx Device index for execution
             * @return true on success
             */
            bool compute(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            /**
             * @brief Compute batched attention
             *
             * @param Q Query tensor [batch_size * seq_len, n_heads, head_dim]
             * @param K Key tensor [batch_size * kv_len, n_kv_heads, head_dim]
             * @param V Value tensor [batch_size * kv_len, n_kv_heads, head_dim]
             * @param output Output tensor [batch_size * seq_len, n_heads, head_dim]
             * @param batch_size Number of sequences in batch
             * @param seq_len Sequence length per batch item
             * @param n_heads Number of query heads
             * @param n_kv_heads Number of key/value heads
             * @param head_dim Dimension per head
             * @param causal Apply causal masking
             * @param window_size Sliding window size (-1 = disabled)
             * @return true on success
             */
            bool compute_batch(
                const float *Q, const float *K, const float *V, float *output,
                int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            /**
             * @brief Compute attention with separate Q and KV lengths (decode mode)
             *
             * Optimized for single-token decode with large KV cache.
             * Uses Flash Decoding algorithm with split-K parallelism.
             *
             * @param Q Query tensor [seq_len, n_heads, head_dim]
             * @param K Key tensor [kv_len, n_kv_heads, head_dim]
             * @param V Value tensor [kv_len, n_kv_heads, head_dim]
             * @param output Output tensor [seq_len, n_heads, head_dim]
             * @param seq_len Query sequence length (typically 1 for decode)
             * @param kv_len KV cache length
             * @param n_heads Number of query heads
             * @param n_kv_heads Number of KV heads
             * @param head_dim Dimension per head
             * @param causal Apply causal masking
             * @param position_offset Starting position (for causal mask)
             * @param device_idx Target device index (-1 uses default)
             * @return true on success
             */
            bool compute_decode(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = true,
                int position_offset = 0,
                int device_idx = -1);

            /**
             * @brief Internal typed implementation
             *
             * Called by compute() after casting float* to ElementType*.
             */
            bool apply_typed(
                const ElementType *Q, const ElementType *K, const ElementType *V,
                ElementType *output,
                int batch_size, int seq_len, int kv_len,
                int n_heads, int n_kv_heads, int head_dim,
                bool causal, int window_size, int position_offset,
                int device_idx,
                const attention::AttentionDeviceParams *device_params = nullptr,
                const float *mask = nullptr,
                int head_start = 0,
                int gqa_n_rep = 0);

            /**
             * @brief Tensor-based attention dispatch
             *
             * Extracts GPU pointers from ITensor and dispatches to compute() or compute_decode().
             * This is the primary entry point for AttentionComputeStage using ITensor* API.
             */
            bool compute_tensor(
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
                int head_start = 0,
                int local_n_heads = -1,
                int local_n_kv_heads = -1,
                int gqa_n_rep = 0,
                const attention::AttentionExecutionPolicy &execution_policy = {},
                const attention::AttentionKVLogicalView &kv_logical_view = {}) override;

        private:
            int device_idx_;
            void *stream_ = nullptr; // hipStream_t

            // Workspace for Flash Decoding partial outputs
            void *partial_output_buf_ = nullptr;
            void *partial_m_buf_ = nullptr; // max scores per split
            void *partial_l_buf_ = nullptr; // logsumexp per split
            size_t workspace_size_ = 0;
            int max_splits_ = 0;

            void allocateWorkspace(int n_heads, int head_dim, int num_splits);
            void freeWorkspace();
        };

        // =====================================================================
        // Full Template Specializations (required for separate compilation)
        // =====================================================================

        /**
         * @brief FP32 Flash Attention kernel specialization
         */
        template <>
        class ROCmFlashAttentionKernelT<ActivationPrecision::FP32> : public ITensorAttention, public IWorkspaceConsumer
        {
        public:
            using ElementType = float;

            /**
             * @brief Create ROCm Flash Attention kernel (legacy constructor)
             * @param device_idx ROCm device index (0-based)
             */
            explicit ROCmFlashAttentionKernelT(int device_idx = -1);

            /**
             * @brief Create ROCm Flash Attention kernel using device context
             *
             * The context supplies device resources only. The executor must
             * bind the exact producer stream before kernel execution.
             *
             * @param ctx Device context (must outlive this kernel)
             * @throws std::runtime_error if ctx is null or not initialized
             */
            explicit ROCmFlashAttentionKernelT(IWorkerGPUContext *ctx);

            ~ROCmFlashAttentionKernelT() override;

            ROCmFlashAttentionKernelT(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT &operator=(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT(ROCmFlashAttentionKernelT &&) noexcept;
            ROCmFlashAttentionKernelT &operator=(ROCmFlashAttentionKernelT &&) noexcept;

            bool supports_device(int device_idx) const override { return device_idx >= 0; }

            void bindGPUStream(ExplicitGPUStream stream) override;

            void clearGPUStreamBinding() override
            {
                dynamic_attn_device_valid_ = false;
                clearDeferredDirectCount();
                stream_ = nullptr;
            }

            /**
             * @brief Pre-capture zero-initialization of self-resetting split-done counters.
             *
             * Called before HIP graph capture via AttentionComputeStage::prepareGraphLaunch()
             * (and opportunistically on non-capturing stream bindings) using TransferEngine
             * workspace metadata publication. Never executes H2D/memset during capture.
             */
            bool prepareSplitDoneCounters(void *stream);

            bool compute(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            bool compute_batch(
                const float *Q, const float *K, const float *V, float *output,
                int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            bool compute_decode(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = true,
                int position_offset = 0,
                int device_idx = -1);

            bool apply_typed(
                const float *Q, const float *K, const float *V, float *output,
                int batch_size, int seq_len, int kv_len,
                int n_heads, int n_kv_heads, int head_dim,
                bool causal, int window_size, int position_offset,
                int device_idx,
                const attention::AttentionDeviceParams *device_params = nullptr,
                const float *mask = nullptr,
                int head_start = 0,
                int gqa_n_rep = 0);

            bool compute_tensor(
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
                int head_start = 0,
                int local_n_heads = -1,
                int local_n_kv_heads = -1,
                int gqa_n_rep = 0,
                const attention::AttentionExecutionPolicy &execution_policy = {},
                const attention::AttentionKVLogicalView &kv_logical_view = {}) override;

            /**
             * @brief Compute compact MTP verifier rows through the GPU small-M decode path.
             *
             * This is the graph-stage proof boundary for M=2..16 verifier rows.
             * One grouped phase grid and one grouped reduction grid consume the
             * shared K/V bank.  Device-resident row metadata selects each row's
             * visible prefix, scalar split partition, and scalar wavefront
             * count, preserving byte identity without row replay.
             */
            bool compute_verifier_rows_decode_equivalent(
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
                const attention::AttentionExecutionPolicy &execution_policy = {}) override;

            /**
             * @brief Decode independent fixed-stride request banks in one HIP grid.
             *
             * K/V use the request-major resident layout emitted by
             * ROCmRingKVCache.  Canonical post-append counts remain on device;
             * a captured metadata kernel derives one row-local parameter record
             * per request/query row before the grouped attention phase.  The
             * method performs no D2H count read and no per-request launch loop.
             *
             * @param Q FP32 request-major query rows.
             * @param K Fixed-stride resident K cache view.
             * @param V Fixed-stride resident V cache view.
             * @param post_append_cached_tokens_device Device count per request.
             * @param output FP32 request-major output rows.
             * @param request_count Number of independent request banks.
             * @param query_rows Consecutive decode rows per request.
             * @param max_kv_len Physical row stride for every request bank.
             * @return true only when the grouped device path launches.
             */
            bool compute_device_request_batch_decode_equivalent(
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
                const attention::AttentionExecutionPolicy &execution_policy = {}) override;

            /// Update device-side attention params for graph-capture replay
            void setDynamicAttnParams(int kv_len, int position_offset) override;
            void setDynamicAttnParams(int kv_len, int position_offset, int query_rows) override;
            bool prepareDynamicAttnParams(
                int kv_len, int position_offset, int query_rows, void *stream,
                int kv_stride = -1) override;
            bool prepareDynamicAttnParamsFromDeviceSequenceState(
                const int *post_append_cached_tokens_device,
                int seq_len,
                int query_rows,
                void *stream,
                int kv_stride,
                const int *active_query_rows_device = nullptr,
                const attention::AttentionPrefillCaptureGeometry &prefill_capture = {},
                const int *device_ring_head = nullptr,
                int ring_capacity = 0) override;
            /**
             * @brief Derive dynamic attention params with explicit opt-in for deferred M=1 direct-count reads.
             *
             * Direct callers using the virtual 9-argument interface always materialize DEVICE_PARAMS
             * (`allow_deferred_direct_count = false`). AttentionComputeStage::execute() opts in only
             * for non-RoPE-on-read single-token decode (`seq_len == 1`), where FlashDecode reads the
             * canonical device count and ring-head pointers directly in registers.
             */
            bool prepareDynamicAttnParamsFromDeviceSequenceState(
                const int *post_append_cached_tokens_device,
                int seq_len,
                int query_rows,
                void *stream,
                int kv_stride,
                const int *active_query_rows_device,
                const attention::AttentionPrefillCaptureGeometry &prefill_capture,
                const int *device_ring_head,
                int ring_capacity,
                bool allow_deferred_direct_count);
            void resetDynamicState() override;

            // =========================================================================
            // IWorkspaceConsumer Interface
            // =========================================================================

            /**
             * @brief Get workspace requirements for Flash Decoding
             *
             * Flash Decoding requires partial output buffers for split-K reduction:
             * - partial_output [batch × n_heads × num_splits × head_dim] FP32
             * - partial_m [batch × n_heads × num_splits] FP32 (max scores)
             * - partial_l [batch × n_heads × num_splits] FP32 (logsumexp)
             *
             * @param m Batch size (typically 1 for decode)
             * @param n Number of heads (n_heads)
             * @param k Head dimension (head_dim)
             * @return WorkspaceRequirements with buffer specifications
             */
            WorkspaceRequirements getWorkspaceRequirements(
                int m = 1, int n = 0, int k = 0) const override;

            /**
             * @brief Bind workspace manager for managed mode
             *
             * When bound, Flash Decoding uses pre-allocated buffers instead of
             * internal hipMalloc allocations (which are extremely slow on ROCm).
             *
             * @param workspace Pointer to workspace manager (NOT owned, must outlive kernel)
             */
            void bindWorkspace(DeviceWorkspaceManager *workspace) override;

            /**
             * @brief Check if workspace is currently bound
             */
            bool hasWorkspace() const override;

            /**
             * @brief Get the currently bound workspace manager
             */
            DeviceWorkspaceManager *getWorkspace() const override;

            // =========================================================================
            // Device Context Support (Phase 4)
            // =========================================================================

            /**
             * @brief Set the device context for this kernel
             * @param ctx Device context (owned by GPUDeviceContextPool, not this kernel)
             */
            void setDeviceContext(IWorkerGPUContext *ctx) { device_ctx_ = ctx; }

            /**
             * @brief Get the currently bound device context
             * @return Device context, or nullptr if not bound
             */
            IWorkerGPUContext *deviceContext() const { return device_ctx_; }

            /**
             * @brief Check if a device context is bound
             * @return true if setDeviceContext() was called with a non-null context
             */
            bool hasDeviceContext() const { return device_ctx_ != nullptr; }

        private:
            int device_idx_;
            void *stream_ = nullptr;
            void *partial_output_buf_ = nullptr;
            void *partial_m_buf_ = nullptr;
            void *partial_l_buf_ = nullptr;
            size_t workspace_size_ = 0;
            int max_splits_ = 0;

            // IWorkspaceConsumer state
            DeviceWorkspaceManager *workspace_ = nullptr;

            // Device Context (Phase 4)
            IWorkerGPUContext *device_ctx_ = nullptr;

            int small_decode_rows_ = 0;
            /// Last explicit geometry associated with the device parameter block.
            int dynamic_attn_kv_len_ = 0;
            int dynamic_attn_kv_stride_ = 0;
            int dynamic_attn_position_offset_ = 0;
            int dynamic_attn_query_rows_ = 1;
            int dynamic_attn_param_rows_ = 1;
            bool dynamic_attn_device_valid_ = false;
            bool dynamic_attn_device_derived_ = false;

            // Deferred M=1 direct device-count state (eliminates separate derive_params launch on FlashDecode).
            bool deferred_direct_count_valid_ = false;
            const int *deferred_post_append_cached_tokens_ = nullptr;
            const int *deferred_ring_head_ = nullptr;
            int deferred_ring_capacity_ = 0;
            int deferred_kv_stride_ = 0;

            // Self-resetting split-done counter initialization tracking (SerialGraphFamily workspace).
            uint64_t split_done_counters_initialized_workspace_id_ = 0;
            void *split_done_counters_initialized_ptr_ = nullptr;
            size_t split_done_counters_initialized_bytes_ = 0;

            /**
             * @brief Enqueue explicit geometry into DEVICE_PARAMS on @p stream.
             *
             * The operation is a tiny graph-capturable HIP kernel. It never
             * allocates host storage and never records a host-to-device memcpy.
             */
            bool writeDynamicAttnParams(
                int kv_len,
                int kv_stride,
                int position_offset,
                int query_rows,
                void *stream);
            void clearDeferredDirectCount() noexcept
            {
                deferred_direct_count_valid_ = false;
                deferred_post_append_cached_tokens_ = nullptr;
                deferred_ring_head_ = nullptr;
                deferred_ring_capacity_ = 0;
                deferred_kv_stride_ = 0;
            }
            bool flushDeferredDirectCountParamsIfNeeded();
            unsigned *resolveFusedSplitDoneCounters(int batch_size, int n_heads, bool &fatal_error);
            bool dynamicAttnParamsReady(
                int kv_len, int position_offset, int query_rows) const;
            void allocateWorkspace(int n_heads, int head_dim, int num_splits);
            void freeWorkspace();
        };

        /**
         * @brief FP16 Flash Attention kernel specialization
         */
        template <>
        class ROCmFlashAttentionKernelT<ActivationPrecision::FP16> : public ITensorAttention, public IWorkspaceConsumer
        {
        public:
            using ElementType = uint16_t;

            /**
             * @brief Create ROCm Flash Attention kernel (legacy constructor)
             * @param device_idx ROCm device index (0-based)
             */
            explicit ROCmFlashAttentionKernelT(int device_idx = -1);

            /**
             * @brief Create ROCm Flash Attention kernel using device context
             * @param ctx Device context (must outlive this kernel)
             * @throws std::runtime_error if ctx is null or not initialized
             */
            explicit ROCmFlashAttentionKernelT(IWorkerGPUContext *ctx);

            ~ROCmFlashAttentionKernelT() override;

            ROCmFlashAttentionKernelT(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT &operator=(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT(ROCmFlashAttentionKernelT &&) noexcept;
            ROCmFlashAttentionKernelT &operator=(ROCmFlashAttentionKernelT &&) noexcept;

            bool supports_device(int device_idx) const override { return device_idx >= 0; }

            void bindGPUStream(ExplicitGPUStream stream) override { stream_ = stream.get(); }
            void clearGPUStreamBinding() override { stream_ = nullptr; }

            bool compute(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            bool compute_batch(
                const float *Q, const float *K, const float *V, float *output,
                int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            bool compute_decode(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = true,
                int position_offset = 0,
                int device_idx = -1);

            bool apply_typed(
                const uint16_t *Q, const uint16_t *K, const uint16_t *V, uint16_t *output,
                int batch_size, int seq_len, int kv_len,
                int n_heads, int n_kv_heads, int head_dim,
                bool causal, int window_size, int position_offset,
                int device_idx,
                const attention::AttentionDeviceParams *device_params = nullptr,
                const float *mask = nullptr);

            bool compute_tensor(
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
                int head_start = 0,
                int local_n_heads = -1,
                int local_n_kv_heads = -1,
                int gqa_n_rep = 0,
                const attention::AttentionExecutionPolicy &execution_policy = {},
                const attention::AttentionKVLogicalView &kv_logical_view = {}) override;

            // =========================================================================
            // IWorkspaceConsumer Interface
            // =========================================================================

            WorkspaceRequirements getWorkspaceRequirements(
                int m = 1, int n = 0, int k = 0) const override;
            void bindWorkspace(DeviceWorkspaceManager *workspace) override;
            bool hasWorkspace() const override;
            DeviceWorkspaceManager *getWorkspace() const override;

            // =========================================================================
            // Device Context Support (Phase 4)
            // =========================================================================

            void setDeviceContext(IWorkerGPUContext *ctx) { device_ctx_ = ctx; }
            IWorkerGPUContext *deviceContext() const { return device_ctx_; }
            bool hasDeviceContext() const { return device_ctx_ != nullptr; }

        private:
            int device_idx_;
            void *stream_ = nullptr;
            void *partial_output_buf_ = nullptr;
            void *partial_m_buf_ = nullptr;
            void *partial_l_buf_ = nullptr;
            size_t workspace_size_ = 0;
            int max_splits_ = 0;

            // IWorkspaceConsumer state
            DeviceWorkspaceManager *workspace_ = nullptr;

            // Device Context (Phase 4)
            IWorkerGPUContext *device_ctx_ = nullptr;

            void allocateWorkspace(int n_heads, int head_dim, int num_splits);
            void freeWorkspace();
        };

        /**
         * @brief BF16 Flash Attention kernel specialization
         *
         * Note: MI50 has limited BF16 support compared to CDNA. This implementation
         * may need to fall back to FP16 or FP32 accumulation paths.
         */
        template <>
        class ROCmFlashAttentionKernelT<ActivationPrecision::BF16> : public ITensorAttention, public IWorkspaceConsumer
        {
        public:
            using ElementType = uint16_t;

            /**
             * @brief Create ROCm Flash Attention kernel (legacy constructor)
             * @param device_idx ROCm device index (0-based)
             */
            explicit ROCmFlashAttentionKernelT(int device_idx = -1);

            /**
             * @brief Create ROCm Flash Attention kernel using device context
             * @param ctx Device context (must outlive this kernel)
             * @throws std::runtime_error if ctx is null or not initialized
             */
            explicit ROCmFlashAttentionKernelT(IWorkerGPUContext *ctx);

            ~ROCmFlashAttentionKernelT() override;

            ROCmFlashAttentionKernelT(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT &operator=(const ROCmFlashAttentionKernelT &) = delete;
            ROCmFlashAttentionKernelT(ROCmFlashAttentionKernelT &&) noexcept;
            ROCmFlashAttentionKernelT &operator=(ROCmFlashAttentionKernelT &&) noexcept;

            bool supports_device(int device_idx) const override { return device_idx >= 0; }

            void bindGPUStream(ExplicitGPUStream stream) override { stream_ = stream.get(); }
            void clearGPUStreamBinding() override { stream_ = nullptr; }

            bool compute(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            bool compute_batch(
                const float *Q, const float *K, const float *V, float *output,
                int batch_size, int seq_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = false,
                int window_size = -1,
                TensorBase *workspace_scores = nullptr,
                TensorBase *workspace_buffer = nullptr,
                TensorBase *workspace_context = nullptr,
                TensorBase *workspace_mask = nullptr,
                bool use_bf16 = false,
                const IMPIContext *mpi_ctx = nullptr,
                int device_idx = -1);

            bool compute_decode(
                const float *Q, const float *K, const float *V, float *output,
                int seq_len, int kv_len, int n_heads, int n_kv_heads, int head_dim,
                bool causal = true,
                int position_offset = 0,
                int device_idx = -1);

            bool apply_typed(
                const uint16_t *Q, const uint16_t *K, const uint16_t *V, uint16_t *output,
                int batch_size, int seq_len, int kv_len,
                int n_heads, int n_kv_heads, int head_dim,
                bool causal, int window_size, int position_offset,
                int device_idx,
                const attention::AttentionDeviceParams *device_params = nullptr,
                const float *mask = nullptr);

            bool compute_tensor(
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
                int head_start = 0,
                int local_n_heads = -1,
                int local_n_kv_heads = -1,
                int gqa_n_rep = 0,
                const attention::AttentionExecutionPolicy &execution_policy = {},
                const attention::AttentionKVLogicalView &kv_logical_view = {}) override;

            // =========================================================================
            // IWorkspaceConsumer Interface
            // =========================================================================

            WorkspaceRequirements getWorkspaceRequirements(
                int m = 1, int n = 0, int k = 0) const override;
            void bindWorkspace(DeviceWorkspaceManager *workspace) override;
            bool hasWorkspace() const override;
            DeviceWorkspaceManager *getWorkspace() const override;

            // =========================================================================
            // Device Context Support (Phase 4)
            // =========================================================================

            void setDeviceContext(IWorkerGPUContext *ctx) { device_ctx_ = ctx; }
            IWorkerGPUContext *deviceContext() const { return device_ctx_; }
            bool hasDeviceContext() const { return device_ctx_ != nullptr; }

        private:
            int device_idx_;
            void *stream_ = nullptr;
            void *partial_output_buf_ = nullptr;
            void *partial_m_buf_ = nullptr;
            void *partial_l_buf_ = nullptr;
            size_t workspace_size_ = 0;
            int max_splits_ = 0;

            // IWorkspaceConsumer state
            DeviceWorkspaceManager *workspace_ = nullptr;

            // Device Context (Phase 4)
            IWorkerGPUContext *device_ctx_ = nullptr;

            void allocateWorkspace(int n_heads, int head_dim, int num_splits);
            void freeWorkspace();
        };

        // Type aliases for convenience
        using ROCmFlashAttentionKernelFP32 = ROCmFlashAttentionKernelT<ActivationPrecision::FP32>;
        using ROCmFlashAttentionKernelFP16 = ROCmFlashAttentionKernelT<ActivationPrecision::FP16>;
        using ROCmFlashAttentionKernelBF16 = ROCmFlashAttentionKernelT<ActivationPrecision::BF16>;

    } // namespace rocm
} // namespace llaminar2
