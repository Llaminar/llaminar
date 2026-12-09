/**
 * @file IWorkspaceConsumer.h
 * @brief Interface for kernels that consume centralized workspace buffers
 *
 * This interface enables kernels to declare their workspace requirements and
 * receive pre-allocated buffers from DeviceWorkspaceManager instead of managing
 * their own ad-hoc allocations.
 *
 * Works with any device type: CPU, CUDA, ROCm.
 * (Formerly IGpuWorkspaceConsumer.h)
 *
 * ## Design Goals
 *
 * 1. **Memory Budgeting**: Centralized allocation allows global VRAM budget control
 * 2. **Hot-Path Efficiency**: No allocations during GEMM execution
 * 3. **Capture Safety**: Capture-sensitive kernels fail loudly when required
 *    workspace is missing instead of allocating scratch internally
 *
 * ## Usage Pattern
 *
 * ```cpp
 * // At graph construction time:
 * auto requirements = kernel->getWorkspaceRequirements(max_m, max_n, max_k);
 * workspaceManager->allocate(requirements);
 *
 * // Bind workspace to kernel:
 * kernel->bindWorkspace(workspaceManager);
 *
 * // During execution (no allocations):
 * kernel->multiply_tensor(A, C, m, n, k);
 * ```
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include <span>
#include <string>
#include <vector>

namespace llaminar2
{

    // Forward declarations
    class DeviceWorkspaceManager;
    struct WorkspaceRequirements;

    /**
     * @brief Where a prepared operation receives its execution scratch.
     *
     * GPU engines retain capture-stable bindings. Immutable CPU engines may
     * serve independent participants concurrently and therefore receive the
     * participant's workspace as an invocation argument instead. This policy
     * describes ownership, not whether a kernel happens to need zero bytes.
     */
    enum class WorkspaceBindingPolicy
    {
        PreparedEngine,
        Invocation,
    };

    /**
     * @brief Interface for kernels that consume centralized workspace buffers
     *
     * Kernels implementing this interface:
     * 1. Declare workspace requirements via getWorkspaceRequirements()
     * 2. Receive pre-allocated buffers via bindWorkspace()
     * 3. Use bound workspace instead of internal allocations
     * 4. Treat missing required workspace as an execution error
     *
     * (Formerly IGpuWorkspaceConsumer)
     */
    class IWorkspaceConsumer
    {
    public:
        virtual ~IWorkspaceConsumer() = default;

        /** @return Binding authority; ordinary capture-bound engines retain their existing policy. */
        virtual WorkspaceBindingPolicy workspaceBindingPolicy() const noexcept
        {
            return WorkspaceBindingPolicy::PreparedEngine;
        }

        // =========================================================================
        // Workspace Requirements Declaration
        // =========================================================================

        /**
         * @brief Get workspace buffer requirements for this kernel
         *
         * Returns the set of buffers this kernel needs for execution at the given
         * dimensions. The caller allocates these buffers in DeviceWorkspaceManager
         * and then calls bindWorkspace().
         *
         * @param m Number of rows (batch size / sequence length)
         * @param n Number of output features (may be 0 if kernel-specific)
         * @param k Number of input features (may be 0 if kernel-specific)
         * @return WorkspaceRequirements describing all needed buffers
         *
         * @note Family setup queries every retained geometry before publishing
         *       storage. M is this operation's row count, never KV context
         *       capacity; live rebinding must not grow published scratch.
         *
         * @note If n and k are 0, kernel uses its internal N_ and K_ dimensions.
         */
        virtual WorkspaceRequirements getWorkspaceRequirements(
            int m, int n = 0, int k = 0) const = 0;

        /**
         * @brief Append scratch required by one fused projection transaction.
         *
         * Ordinary per-kernel requirements describe a projection that executes
         * by itself.  A first-class fused GEMM may additionally keep several
         * projection partials live at once.  The stage that owns that bundle
         * calls this method exactly once on its anchor kernel with the complete
         * ordered output-width inventory.  This prevents a large singleton,
         * such as an LM head, from being mistaken for a maximum-width fused
         * bundle while still letting a backend declare its exact concurrent
         * layout.
         *
         * The default implementation is intentionally empty: backends whose
         * fused implementation does not need extra simultaneous scratch retain
         * only their ordinary per-kernel requirements.
         *
         * @param requirements Aggregate requirements owned by the calling stage.
         * @param m Maximum rows represented by the captured fused transaction.
         * @param projection_columns Ordered output width of every projection in
         *        the transaction. Repeated widths are significant.
         * @param k Shared input width for the fused transaction.
         */
        virtual void appendFusedProjectionWorkspaceRequirements(
            WorkspaceRequirements &requirements,
            int m,
            std::span<const int> projection_columns,
            int k) const
        {
            (void)requirements;
            (void)m;
            (void)projection_columns;
            (void)k;
        }

        /**
         * @brief Declare storage for preserving the output addend of a beta epilogue.
         * @param requirements Calling stage's admitted named-buffer requirements.
         * @param m Maximum simultaneously live product rows.
         * @param n Product/output columns, not the input reduction width.
         *
         * Call only when beta is nonzero. Backends that accumulate directly
         * need no additional storage; CPU NativeQuantised preserves the prior output
         * while its unchanged GEMM writes a separate complete product.
         */
        virtual void appendOutputAccumulationWorkspaceRequirements(
            WorkspaceRequirements &requirements, int m, int n) const
        {
            (void)requirements;
            (void)m;
            (void)n;
        }

        // =========================================================================
        // Workspace Binding
        // =========================================================================

        /**
         * @brief Add the intermediate required by a selected SwiGLU/down operation.
         * @param requirements Stage-owned aggregate of simultaneously live buffers.
         * @param m Maximum rows, including grouped verification.
         * @param k Down-projection input width, not output width.
         *
         * Plain projections do not request this transform. Backends that fuse
         * it entirely in registers need no additional storage.
         */
        virtual void appendSwiGLUWorkspaceRequirements(
            WorkspaceRequirements &requirements, int m, int k) const
        {
            (void)requirements;
            (void)m;
            (void)k;
        }

        /**
         * @brief Bind a workspace manager to this kernel
         *
         * Prepared-engine policy retains a borrowed binding. Invocation policy
         * retains no kernel-global pointer; the owning stage supplies its arena
         * with every call. In either case, the manager must have allocated the
         * declared requirements before execution.
         *
         * @param workspace Pointer to workspace manager (NOT owned, must outlive kernel)
         *                  Pass nullptr to unbind during allocator rebuilds.
         *
         * @note Thread Safety: This method should only be called during setup,
         *       not during concurrent kernel execution.
         */
        virtual void bindWorkspace(DeviceWorkspaceManager *workspace) = 0;

        /**
         * @brief End a prepared-engine binding before its arena retires.
         *
         * Invocation-owned engines have no persistent pointer to clear. An
         * absent required workspace is an execution error, never permission to
         * construct replacement buffers in the hot path.
         */
        virtual void unbindWorkspace()
        {
            bindWorkspace(nullptr);
        }

        // =========================================================================
        // Workspace Query
        // =========================================================================

        /**
         * @brief Check if a workspace is currently bound
         *
         * @return true if bindWorkspace() was called with non-null workspace
         */
        virtual bool hasWorkspace() const = 0;

        /**
         * @brief Get the currently bound workspace manager
         *
         * @return Pointer to bound workspace manager, or nullptr if not bound
         */
        virtual DeviceWorkspaceManager *getWorkspace() const = 0;
    };

    // =============================================================================
    // Standard Buffer Names for GEMM Kernels
    // =============================================================================

    /**
     * Standard buffer names used by GEMM workspace consumers.
     *
     * Using consistent names across CUDA/ROCm kernels enables the workspace
     * manager to share buffers between different kernel types on the same device.
     */
    namespace GemmWorkspaceBuffers
    {
        // INT8 quantization buffers
        constexpr const char *QUANT_A = "gemm_quant_a";                       ///< [M × K] INT8 quantized activations
        constexpr const char *SCALES_A = "gemm_scales_a";                     ///< [M] FP32 per-row activation scales (row-wise mode)
        constexpr const char *SCALES_A_BLOCKWISE = "gemm_scales_a_blockwise"; ///< [M × blocks_per_row] FP32 per-block activation scales (blockwise mode)
        constexpr const char *SUMS_A_BLOCKWISE = "gemm_sums_a_blockwise";     ///< M * blocks_per_row INT32 sums; CUDA block-major, ROCm row-major
        constexpr const char *ACC_INT32 = "gemm_acc_int32";                   ///< [M × N] INT32 accumulator

        // FP32 temporary buffers
        constexpr const char *TEMP_A_FP32 = "gemm_temp_a_fp32"; ///< [M × K] FP32 activation copy
        constexpr const char *TEMP_C_FP32 = "gemm_temp_c_fp32"; ///< [M × N] FP32 output copy

        // FP16 slab buffers (for slab-based FP16 GEMM)
        constexpr const char *SLAB_A_FP16 = "gemm_slab_a_fp16"; ///< [slab_m × slab_k] FP16 A slab
        constexpr const char *SLAB_B_FP16 = "gemm_slab_b_fp16"; ///< [slab_k × slab_n] FP16 B slab
        constexpr const char *SLAB_C_FP16 = "gemm_slab_c_fp16"; ///< [slab_m × slab_n] FP16 C slab

        // Full-matrix FP16 buffers (legacy path, deprecated in managed mode)
        constexpr const char *FULL_A_FP16 = "gemm_full_a_fp16"; ///< [M × K] FP16 full matrix
        constexpr const char *FULL_B_FP16 = "gemm_full_b_fp16"; ///< [K × N] FP16 full matrix
        constexpr const char *FULL_C_FP16 = "gemm_full_c_fp16"; ///< [M × N] FP16 full matrix

        // ROCm scatter+reduce partial buffer for fused GEMV
        constexpr const char *ROCM_SCATTER_PARTIAL = "rocm_scatter_partial"; ///< [KB_MAX × N] FP32 scatter partials
        constexpr const char *ROCM_SCATTER_PARTIAL_BATCHED = "rocm_scatter_partial_batched"; ///< [batch × KB_MAX × N] FP32 scatter partials
        constexpr const char *ROCM_SELFREDUCE_COUNTERS = "rocm_selfreduce_counters"; ///< [ceil(N/128)] INT32 self-reduce counters
        constexpr const char *ROCM_PERSISTENT_HC_BARRIER = "rocm_persistent_hc_barrier"; ///< [8] UINT32 4-phase resident grid barrier state
        constexpr const char *ROCM_LM_HEAD_ARGMAX_COMPLETION = "rocm_lm_head_argmax_completion"; ///< [1] UINT32 self-resetting last-CTA completion counter for fused LMHead+ShardLocalArgmax
        // Track 70 Certified Q4_0_L2opt M=1 LMHead shadow screen scratch (overlaid across non-concurrent graphs)
        constexpr const char *LM_HEAD_SHADOW_UB = "lm_head_shadow_ub";                         ///< [N] FP32 Pass 1 certified upper bounds
        constexpr const char *LM_HEAD_SHADOW_SURVIVOR_IDS = "lm_head_shadow_survivor_ids";     ///< [N] INT32 compacted survivor local row indices
        constexpr const char *LM_HEAD_SHADOW_CONTROL = "lm_head_shadow_control";               ///< [16] UINT32 device control block (norm/seed/count/self-resetting retire ctrs)

        // ROCm FP32 hipBLAS batched pointer arrays for graph-capturable fused projections
        constexpr const char *ROCM_FP32_BATCH_A_PTRS = "rocm_fp32_batch_a_ptrs"; ///< [batch] device pointers to A matrices
        constexpr const char *ROCM_FP32_BATCH_B_PTRS = "rocm_fp32_batch_b_ptrs"; ///< [batch] device pointers to B matrices
        constexpr const char *ROCM_FP32_BATCH_C_PTRS = "rocm_fp32_batch_c_ptrs"; ///< [batch] device pointers to C matrices
        constexpr const char *CUDA_FP32_BATCH_A_PTRS = "cuda_fp32_batch_a_ptrs"; ///< [batch] device pointers to A matrices
        constexpr const char *CUDA_FP32_BATCH_B_PTRS = "cuda_fp32_batch_b_ptrs"; ///< [batch] device pointers to B matrices
        constexpr const char *CUDA_FP32_BATCH_C_PTRS = "cuda_fp32_batch_c_ptrs"; ///< [batch] device pointers to C matrices
        constexpr const char *ROCM_FP32_MAPPED_REDIRECT = "rocm_fp32_mapped_redirect"; ///< [M × N] HBM redirect for mapped FP32 outputs
        constexpr const char *CUDA_FP32_MAPPED_REDIRECT = "cuda_fp32_mapped_redirect"; ///< [batch × M × N] HBM redirect for mapped FP32 outputs

        // GEMV kpar partials buffer for CUDA NativeQuantised two-phase reduction
        constexpr const char *GEMV_KPAR_PARTIALS = "gemv_kpar_partials"; ///< [kpar × bounded verifier rows × N] FP32 serial/grouped reduction arena
        constexpr const char *CUDA_CONCURRENT_DECODE_GEMV_KPAR_PARTIALS = "cuda_concurrent_decode_gemv_kpar_partials"; ///< aligned side-stream [kpar × bounded rows × stream_N] FP32 GEMV partials

        // CUDA NativeQuantised public-M1 K-partition scratch. This persistent arena
        // is sized before capture and shared only across non-concurrent graphs.
        constexpr const char *CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS = "cuda_native_quantised_prefill_canonical_kpart_partials"; ///< serial [kpart × M × N], concurrent [slot × kpart × M × max_N] FP32 partials
        constexpr const char *CUDA_CONCURRENT_PREFILL_ACC_INT32 = "cuda_concurrent_prefill_acc_int32";               ///< per-slot [M × max_N] INT32 accumulator

        // Fixed-K explicit-operand prefill projections publish one FP32 chain per
        // K partition before their ordered fold; bounded by the schedule policy.
        constexpr const char *FIXED_K_PARTIALS = "gemm_fixed_k_partials"; ///< [partitions × M × group columns] FP32 partition chains
    }

    // =============================================================================
    // Standard Buffer Names for Embedding Kernels
    // =============================================================================

    /**
     * Standard buffer names used by embedding workspace consumers.
     *
     * Using consistent names across CUDA/ROCm kernels enables the workspace
     * manager to share buffers between different kernel types on the same device.
     */
    namespace EmbeddingWorkspaceBuffers
    {
        constexpr const char *TOKEN_IDS = "embed_token_ids"; ///< [max_seq_len] INT32 token IDs
    }

    /**
     * Standard buffer names used by RoPE workspace consumers.
     *
     * Using consistent names across CUDA/ROCm kernels enables the workspace
     * manager to share buffers between different kernel types on the same device.
     */
    namespace RoPEWorkspaceBuffers
    {
        constexpr const char *POSITION_IDS = "rope_position_ids";   ///< [max_seq_len] INT32 position IDs
        constexpr const char *INV_FREQ = "rope_inv_freq";           ///< Fixed slots of immutable [head_dim/2] FP32 frequency tables
        constexpr const char *DEVICE_PARAMS = "rope_device_params"; ///< RoPEDeviceParams struct for graph capture
        constexpr const char *CPU_ANGLES = "cpu_rope_angles";      ///< CPU absolute-position angle planes, rows x head_dim/2
    }

} // namespace llaminar2
